"""Per-op profile of one task-297 tile forward.

  sim mode (works now, ttsim or card): op counts per op type from a ttnn graph capture in NO_DISPATCH mode,
    so no kernel runs and the full 112x112x128 tile costs seconds.
      tools/vm_run.sh python scripts/profile_ops.py --mode sim --tile 112 112 128
  hw mode (card only): per-op device time. Needs tt-metal built with the device profiler (the ttsim VM
    build uses --disable-profiler) and TT_METAL_DEVICE_PROFILER=1. Runs one warm forward, dumps the
    profiler, and leaves the ops CSV under $TT_METAL_HOME/generated/profiler/reports/ for
    tt_metal/tools/profiler/process_ops_logs.py.
      TT_METAL_DEVICE_PROFILER=1 python scripts/profile_ops.py --mode hw --profile fast

Writes eval/sim/profile_ops_<mode>_<profile>_<D>x<H>x<W>.json.
"""
import argparse
import collections
import json
import os
import time
from dataclasses import replace

import torch
import ttnn

from tt_totalseg import config
from tt_totalseg.tt import build, load_297_block_and_weights, open_device
from tt_totalseg._vendor.tt_med_common.unet import ops
from tt_totalseg.tt.profiles import PROFILES


def op_counts_sim(net, x) -> dict:
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        net.forward_device(ops.to_device(x, net.device))
    finally:
        graph = ttnn.graph.end_graph_capture()
    counts = collections.Counter()
    for node in graph:
        if node.get("node_type") == "function_start" and node.get("stacking_level", 1) == 1:
            counts[node["params"]["name"]] += 1
    return dict(counts.most_common())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sim", "hw"], default="sim")
    ap.add_argument("--profile", choices=["fast", "accurate"], default="accurate")
    ap.add_argument("--tile", type=int, nargs=3, default=[112, 112, 128])
    ap.add_argument("--fused-norm", action="store_true", help="InstanceNormAct as the fused generic_op")
    a = ap.parse_args()
    block, sd = load_297_block_and_weights()
    net = build(block, sd, replace(PROFILES[a.profile], fused_norm=a.fused_norm))
    x = torch.randn(1, 1, *a.tile)
    out = {"mode": a.mode, "profile": a.profile, "fused_norm": a.fused_norm, "tile": a.tile}
    if a.mode == "sim":
        out["op_counts"] = op_counts_sim(net, x)
        out["n_ops"] = sum(out["op_counts"].values())
    else:
        if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
            raise SystemExit("hw mode needs TT_METAL_DEVICE_PROFILER=1 and a profiler-enabled tt-metal build")
        net(x)
        t0 = time.perf_counter()
        net(x)
        out["host_wall_s_warm"] = time.perf_counter() - t0
        ttnn.ReadDeviceProfiler(open_device())
        out["next_step"] = "python $TT_METAL_HOME/tt_metal/tools/profiler/process_ops_logs.py for the per-op CSV"
    path = config.PORT_ROOT / "eval" / "sim" / f"profile_ops_{a.mode}_{a.profile}_{'x'.join(map(str, a.tile))}{'_fusednorm' if a.fused_norm else ''}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
