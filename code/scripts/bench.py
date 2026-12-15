#!/usr/bin/env python3
"""Stage breakdown of warm `model(...)` calls: p50 / p99 per stage over --iters calls after --warm calls.

    python code/scripts/bench.py --host-only                 # host stages only, no device: the network returns zeros
    python code/scripts/bench.py --profile accurate          # tt backend (a p150, or ttsim)
    python code/scripts/bench.py --backend cpu_fp32          # the fp32 CPU reference

Stages are the timings the Python API reports: `load` (decode the NIfTI), `resample_in`, `part_<task id>`
(nnU-Net preprocessing, every tile through the network, Gaussian blending, export), `resample_out`, and `call` (end to
end). With --host-only every network call returns zero logits of the right shape, so `part_*` is host work only.
On ttsim the numbers are simulator wall times, not hardware latency; this script says so in its output.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SAMPLE = Path(__file__).resolve().parents[1] / "tt_totalseg" / "samples" / "totalseg_s0802_ct_3mm.nii.gz"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=str(SAMPLE))
    ap.add_argument("--variant")
    ap.add_argument("--backend", choices=["tt", "cpu_fp32"], default="tt")
    ap.add_argument("--profile", choices=["fast", "accurate"])
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import torch
    from tt_totalseg.api import TotalSegmentator
    backend = "cpu_fp32" if a.host_only else a.backend
    model = TotalSegmentator.from_pretrained(backend=backend, profile=a.profile, variant=a.variant, warmup=False)
    if a.host_only:
        for rt in model._runtime(model.default_variant):
            n, ps = rt.num_classes, rt.part.patch_size
            rt.forwards[:] = [lambda x, n=n, ps=ps: torch.zeros(1, n, *ps)] * len(rt.forwards)
    simulator = bool(os.environ.get("TT_METAL_SIMULATOR")) and backend == "tt"
    runs = []
    for i in range(a.warm + a.iters):
        out = model(a.input)
        if i >= a.warm:
            runs.append(out.timing_ms)
    model.close()
    stages = {k: {"p50": round(pct([r[k] for r in runs], 50), 3), "p99": round(pct([r[k] for r in runs], 99), 3),
                  "mean": round(statistics.mean(r[k] for r in runs), 3)} for k in runs[0]}
    report = {"input": Path(a.input).name, "variant": out.variant, "backend": backend, "host_only": a.host_only,
              "profile": out.profile, "iters": a.iters, "warm": a.warm, "stages_ms": stages,
              "note": ("simulator: timings are not hardware latency" if simulator else
                       "host stages only; the network returned zeros" if a.host_only else "")}
    if simulator:
        print("simulator: timings are not hardware latency")
    for k, v in stages.items():
        print(f"{k:14s} p50 {v['p50']:10.1f} ms  p99 {v['p99']:10.1f} ms")
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
