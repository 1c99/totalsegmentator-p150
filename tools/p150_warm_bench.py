#!/usr/bin/env python3
"""Warm per-tile and per-volume times of one variant in one process, untraced and traced, with a host breakdown.

    TT_TOTALSEG_FUSED_NORM=1 python tools/p150_warm_bench.py --profile accurate --out warm.json [--variant V] [--input X]
        [--tile-io host|device]

The norm path follows $TT_TOTALSEG_FUSED_NORM (tt/profiles.py), so one process measures one (profile, norm path).
With --tile-io host (sets $TT_TOTALSEG_TILE_IO) every network runs untraced, then traced (tt_med_common.unet.trace);
with --tile-io device (the default) it runs through the engine's tile_io (`device_io`), and the tile row also records
whether its logits equal the host path's untraced logits bit for bit. All times are warm: the model is loaded, the
device programs are compiled and, for the traced rows, the trace is captured before the first timed call.

tile: `call` is TtUNet(x) on a random tile of the patch size, host fp32 in and out. `device` is the device time of one
forward alone (untraced: the ops dispatched on a tile already in DRAM, then a device sync; traced: execute_trace and
a sync). `to_host` reads the logits back and converts them to fp32 NCDHW; `to_host_read` is the device-to-host read
alone (ttnn.from_device) and `to_host_to_torch` the ttnn-to-torch step of that host tensor. For `device_io`,
`to_host` is tile_io.download (device permute, channel slice, read, fp32).

volume: `model(input)` stage times (api timing_ms) plus a split of the part stage: `preprocess` (nnU-Net
preprocessing), `tile_in` (host tile to bf16 NDHWC), `device_wait` (sync before the read-back), `tile_out` (read-back
and fp32 conversion), `dispatch` (the rest of the network call: op dispatch, untraced only), `window_host` (the
sliding window minus the network calls: tiling, Gaussian weighting, fp16 accumulation, finiteness checks), `argmax`,
`export` (resample of the logits to the cropped shape, argmax, uncrop; argmax included), `write_seg`, and `encode`
(SegmentationOutput.to_dict, the gzip+base64 NIfTI the server returns).
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
SAMPLE = ROOT / "code" / "tt_totalseg" / "samples" / "totalseg_s0802_ct_3mm.nii.gz"


def stats(xs):
    return {"n": len(xs), "median_ms": round(statistics.median(xs), 3), "min_ms": round(min(xs), 3),
            "max_ms": round(max(xs), 3)}


class Timers:
    """Accumulating wall timers around module attributes; `take()` returns and clears the ms per name."""

    def __init__(self):
        self.ms = defaultdict(float)

    def wrap(self, owner, attr, name):
        fn = getattr(owner, attr)

        def timed(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.ms[name] += (time.perf_counter() - t0) * 1e3
        setattr(owner, attr, timed)
        return fn

    def take(self):
        out = {k: round(v, 3) for k, v in self.ms.items()}
        self.ms.clear()
        return out


def tile_bench(net, x, iters, traced):
    import ttnn
    from tt_totalseg._vendor.tt_med_common.unet import ops, trace
    net.traced = traced
    for _ in range(2):
        net(x)
    call = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = net(x)
        call.append((time.perf_counter() - t0) * 1e3)
    dev, back, read, to_torch = [], [], [], []
    for _ in range(iters):
        if traced:
            assert trace.is_live(net, tuple(x.shape))
            ttnn.synchronize_device(net.device)
            t0 = time.perf_counter()
            ttnn.execute_trace(net.device, trace._live.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(net.device)
            dev.append((time.perf_counter() - t0) * 1e3)
            logits = trace._live.logits
        else:
            x_dev = ops.to_device(x, net.device)
            ttnn.synchronize_device(net.device)
            t0 = time.perf_counter()
            logits = net.forward_device(x_dev)["logits"]
            ttnn.synchronize_device(net.device)
            dev.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(x_dev)
        t0 = time.perf_counter()
        ops.to_host(logits, net.num_classes, net.spec.ndim)
        back.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        host = ttnn.from_device(logits)
        t1 = time.perf_counter()
        ttnn.to_torch(host)
        read.append((t1 - t0) * 1e3)
        to_torch.append((time.perf_counter() - t1) * 1e3)
        if not traced:
            ttnn.deallocate(logits)
    return {"call": stats(call), "device": stats(dev), "to_host": stats(back), "to_host_read": stats(read),
            "to_host_to_torch": stats(to_torch),
            "logits_sha256": hashlib.sha256(out.numpy().tobytes()).hexdigest()}


def tile_bench_device_io(net, x, iters):
    import torch
    import ttnn
    from tt_totalseg._vendor.tt_med_common.unet import tile_io
    for _ in range(2):
        net.tile_forward(x, "device")
    call = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = net.tile_forward(x, "device")
        call.append((time.perf_counter() - t0) * 1e3)
    dev, back = [], []
    for _ in range(iters):
        x_dev = tile_io.upload(x, net.device)
        ttnn.synchronize_device(net.device)
        t0 = time.perf_counter()
        logits = net.forward_device(x_dev)["logits"]
        ttnn.synchronize_device(net.device)
        dev.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(x_dev)
        t0 = time.perf_counter()
        tile_io.download(logits, net.num_classes)
        back.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(logits)
    host = net.untraced(x)
    return {"call": stats(call), "device": stats(dev), "to_host": stats(back),
            "logits_sha256": hashlib.sha256(out.numpy().tobytes()).hexdigest(),
            "host_untraced_logits_sha256": hashlib.sha256(host.numpy().tobytes()).hexdigest(),
            "equals_host_untraced": bool(torch.equal(out, host))}


def volume_bench(model, image, iters, traced, timers):
    for rt in model._runtime(model.default_variant):
        for f in rt.forwards:
            f.net.traced = traced
    model(image)
    timers.take()
    rows = []
    for _ in range(iters):
        out = model(image)
        t0 = time.perf_counter()
        out.to_dict(True)
        encode = (time.perf_counter() - t0) * 1e3
        b = timers.take()
        net = b.pop("net_call", 0.0)
        b["dispatch"] = round(net - b.get("tile_in", 0) - b.get("device_wait", 0) - b.get("tile_out", 0), 3)
        b["window_host"] = round(b.pop("window", 0.0) - net, 3)
        rows.append({"timing_ms": out.timing_ms, "breakdown_ms": {**b, "encode": round(encode, 3)},
                     "label_image_sha256": hashlib.sha256(out.labels.tobytes()).hexdigest()})
    keys = sorted({k for r in rows for k in r["timing_ms"]})
    bkeys = sorted({k for r in rows for k in r["breakdown_ms"]})
    return {"timing_ms": {k: stats([r["timing_ms"][k] for r in rows]) for k in keys},
            "breakdown_ms": {k: stats([r["breakdown_ms"].get(k, 0.0) for r in rows]) for k in bkeys},
            "label_image_sha256": sorted({r["label_image_sha256"] for r in rows})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["fast", "accurate"], required=True)
    ap.add_argument("--variant", default="total/fast")
    ap.add_argument("--input", type=Path, default=SAMPLE)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--tile-iters", type=int, default=10)
    ap.add_argument("--tile-io", choices=["host", "device"], default="device")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ["TT_TOTALSEG_TILE_IO"] = a.tile_io
    import torch
    import ttnn
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    from tt_totalseg.api import TotalSegmentator
    from tt_totalseg.host import variant_pipeline as vp
    from tt_totalseg._vendor.tt_med_common.unet import ops, tile_io
    from tt_totalseg.tt.profiles import get_profile

    model = TotalSegmentator.from_pretrained(backend="tt", profile=a.profile, variant=a.variant)
    rts = model._runtime(a.variant)
    net = rts[0].forwards[0].net
    torch.manual_seed(0)
    x = torch.randn(1, rts[0].part.num_input_channels, *rts[0].part.patch_size)
    modes = ("untraced", "traced") if a.tile_io == "host" else ("device_io",)
    if a.tile_io == "host":
        tiles = {mode: tile_bench(net, x, a.tile_iters, mode == "traced") for mode in modes}
    else:
        tiles = {"device_io": tile_bench_device_io(net, x, a.tile_iters)}

    timers = Timers()
    timers.wrap(vp, "preprocess_part", "preprocess")
    timers.wrap(vp, "sliding_window_logits", "window")
    timers.wrap(vp, "convert_predicted_logits_to_segmentation_with_correct_shape", "export")
    timers.wrap(vp, "_write_like_nnunet", "write_seg")
    timers.wrap(LabelManager, "convert_logits_to_segmentation", "argmax")
    timers.wrap(ops, "to_host_tensor", "tile_in")
    timers.wrap(ops, "to_host", "tile_out")
    timers.wrap(tile_io, "upload", "tile_in")
    tile_io_download = timers.wrap(tile_io, "download", "tile_out")
    timed_download = tile_io.download

    def synced_download(t, *args, **kw):
        t0 = time.perf_counter()
        ttnn.synchronize_device(model._device)
        timers.ms["device_wait"] += (time.perf_counter() - t0) * 1e3
        return timed_download(t, *args, **kw)
    tile_io.download = synced_download
    for rt in rts:
        for i, f in enumerate(rt.forwards):
            rt.forwards[i] = _timed_forward(f, timers)
    ops_to_host = ops.to_host

    def synced_to_host(t, *args, **kw):
        t0 = time.perf_counter()
        ttnn.synchronize_device(model._device)
        timers.ms["device_wait"] += (time.perf_counter() - t0) * 1e3
        return ops_to_host(t, *args, **kw)
    ops.to_host = synced_to_host
    volumes = {mode: volume_bench(model, str(a.input), a.iters, mode == "traced", timers) for mode in modes}
    model.close()
    tile_io.download = tile_io_download
    p = get_profile(a.profile)
    report = {"variant": a.variant, "input": a.input.name, "profile": a.profile, "fused_norm": p.fused_norm,
              "patch_size": list(rts[0].part.patch_size), "num_classes": rts[0].num_classes,
              "networks": sum(len(rt.forwards) for rt in rts), "tile_iters": a.tile_iters, "iters": a.iters,
              "tile_io": a.tile_io, "tile": tiles, "volume": volumes}
    if a.tile_io == "host":
        report["traced_equals_untraced"] = {
            "tile_logits": tiles["traced"]["logits_sha256"] == tiles["untraced"]["logits_sha256"],
            "label_map": volumes["traced"]["label_image_sha256"] == volumes["untraced"]["label_image_sha256"]}
    else:
        report["device_io_equals_host_untraced"] = {"tile_logits": tiles["device_io"]["equals_host_untraced"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"tile_call_ms": {m: tiles[m]["call"]["median_ms"] for m in tiles},
                      "tile_device_ms": {m: tiles[m]["device"]["median_ms"] for m in tiles},
                      "volume_call_ms": {m: volumes[m]["timing_ms"]["call"]["median_ms"] for m in volumes},
                      **report.get("traced_equals_untraced", report.get("device_io_equals_host_untraced"))}))


def _timed_forward(f, timers):
    def timed(x):
        t0 = time.perf_counter()
        try:
            return f(x)
        finally:
            timers.ms["net_call"] += (time.perf_counter() - t0) * 1e3
    timed.net = f.net
    return timed


if __name__ == "__main__":
    main()
