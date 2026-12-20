#!/usr/bin/env python3
"""Fused InstanceNorm kernel against the TTNN composite on a p150, per call site of one task-297 tile and for the whole
tile, same inputs on both paths.

    python tools/p150_norm_bench.py --profile accurate --out packaging/evidence/p150/fused_norm_bench_accurate.json

One warm forward of a 112 x 112 x 128 tile (fixed-seed normal input, the pinned checkpoint) records the input of every
InstanceNormAct call. For each distinct call shape the recorded input goes through the composite and through the
kernel; both outputs are compared with torch fp32 instance_norm on the same input and with each other, and each path
is timed --iters times, alternating, with the device synchronized before and after every call (device time of the
norm, its tilize and untilize, plus host dispatch). The whole tile forward is timed the same way with every norm on
one path, and the two logits are compared. tile_call_with_host_io_composite times net(x): host fp32 tile in, upload,
forward, logits back to host fp32 NCDHW (the call the sliding window makes per tile).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))


def stats(seconds) -> dict:
    ms = [s * 1000 for s in seconds]
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 4), "min_ms": round(min(ms), 4),
            "max_ms": round(max(ms), 4)}


def sites(calls) -> list:
    """[(shape, residual, act)] in call order -> distinct sites with their call count per forward."""
    out = {}
    for shape, residual, act in calls:
        key = (tuple(shape), residual, act)
        out.setdefault(key, {"shape": key[0], "residual": residual, "act": act, "calls_per_forward": 0})
        out[key]["calls_per_forward"] += 1
    return list(out.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["fast", "accurate"], default="accurate")
    ap.add_argument("--tile", type=int, nargs=3, default=[112, 112, 128])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    import ttnn
    from tt_totalseg.tt import build, device_info, load_297_block_and_weights, open_device
    from tt_totalseg._vendor.tt_med_common.unet import ops
    from tt_totalseg._vendor.tt_med_common.unet.compare import metrics

    block, sd = load_297_block_and_weights()
    net = build(block, sd, a.profile)
    dev = open_device()
    torch.manual_seed(0)
    x = torch.randn(1, 1, *a.tile)
    xd = ops.to_device(x, dev)

    recorded, norms = [], []
    orig = ops.InstanceNormAct.__call__

    def spy(self, t, residual=None):
        recorded.append((self, ttnn.to_torch(t).float(), None if residual is None else ttnn.to_torch(residual).float()))
        return orig(self, t, residual)
    ops.InstanceNormAct.__call__ = spy
    try:
        ttnn.deallocate(net.forward_device(xd)["logits"])
    finally:
        ops.InstanceNormAct.__call__ = orig
    for inst, _, _ in recorded:
        if all(inst is not n for n in norms):
            norms.append(inst)

    def sync():
        ttnn.synchronize_device(dev)

    def timed(fn):
        sync()
        t0 = time.perf_counter()
        y = fn()
        sync()
        return time.perf_counter() - t0, y

    def set_fused(on):
        for n in norms:
            n.fused = on

    calls = [(tuple(t.shape), r is not None, inst.slope is not None) for inst, t, r in recorded]
    rows = []
    for site in sites(calls):
        i = calls.index((site["shape"], site["residual"], site["act"]))
        inst, t, r = recorded[i]
        c = t.shape[-1]
        g = ttnn.to_torch(inst.gamma).float().reshape(-1)[:c]
        b = ttnn.to_torch(inst.beta).float().reshape(-1)[:c]
        xin = t.permute(0, 4, 1, 2, 3)
        ref = F.instance_norm(xin, weight=g, bias=b, eps=inst.eps)
        ref = ref + r.permute(0, 4, 1, 2, 3) if r is not None else ref
        ref = F.leaky_relu(ref, inst.slope) if inst.slope is not None else ref
        td = ttnn.from_torch(t.bfloat16(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rd = None if r is None else ttnn.from_torch(r.bfloat16(), device=dev, dtype=ttnn.bfloat16,
                                                    layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        outs, times = {}, {"composite": [], "fused": []}
        for k in range(a.iters + 1):
            for mode in (("composite", "fused") if k % 2 == 0 else ("fused", "composite")):
                inst.fused = mode == "fused"
                dt, y = timed(lambda: inst(td, rd))
                if k == 0:
                    outs[mode] = ttnn.to_torch(y).float()[..., :c].permute(0, 4, 1, 2, 3)
                else:
                    times[mode].append(dt)
                ttnn.deallocate(y)
        inst.fused = False
        row = {**site, "channels": c, "rows": int(t[0, ..., 0].numel()),
               "composite": {**stats(times["composite"]), **metrics(outs["composite"], ref)},
               "fused": {**stats(times["fused"]), **metrics(outs["fused"], ref)},
               "fused_vs_composite": metrics(outs["fused"], outs["composite"])}
        row["speedup_composite_over_fused"] = round(row["composite"]["median_ms"] / row["fused"]["median_ms"], 3)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("shape", "residual", "calls_per_forward", "speedup_composite_over_fused")}),
              row["composite"]["median_ms"], row["fused"]["median_ms"], row["composite"]["nrmse"], row["fused"]["nrmse"], flush=True)

    tile = {"composite": [], "fused": []}
    logits = {}
    for k in range(a.iters + 1):
        for mode in (("composite", "fused") if k % 2 == 0 else ("fused", "composite")):
            set_fused(mode == "fused")
            dt, out = timed(lambda: net.forward_device(xd)["logits"])
            if k == 0:
                logits[mode] = ops.to_host(out, net.num_classes)
            else:
                tile[mode].append(dt)
            ttnn.deallocate(out)
    set_fused(False)
    with_io = []
    for _ in range(a.iters):
        sync()
        t0 = time.perf_counter()
        net(x)
        with_io.append(time.perf_counter() - t0)
    per_forward = {m: sum(r[m]["median_ms"] * r["calls_per_forward"] for r in rows) for m in ("composite", "fused")}
    report = {"device": "p150a", "device_info": device_info(), "profile": a.profile, "tile": a.tile, "iters": a.iters,
              "input": "torch.manual_seed(0); torch.randn(1, 1, *tile); task 297 pinned checkpoint",
              "norm_calls_per_forward": len(calls), "sites": rows,
              "norm_time_per_forward_ms": {m: round(v, 3) for m, v in per_forward.items()},
              "tile_forward_device": {m: stats(v) for m, v in tile.items()},
              "tile_call_with_host_io_composite": stats(with_io),
              "tile_logits_fused_vs_composite": metrics(logits["fused"], logits["composite"]),
              "tile_argmax_agreement_fused_vs_composite": float((logits["fused"].argmax(1) == logits["composite"].argmax(1)).float().mean()),
              "timing": "perf_counter around one call, ttnn.synchronize_device before and after; warm (first call of each "
                        "path untimed); paths alternate every iteration; untraced"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("norm_time_per_forward_ms", "tile_forward_device",
                                              "tile_argmax_agreement_fused_vs_composite")}, indent=1))


if __name__ == "__main__":
    main()
