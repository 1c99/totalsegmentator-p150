#!/usr/bin/env python3
"""Quickstart: the model card's Python snippet on the shipped sample CT.

    pip install -e .                                   # once, from the repo root, in an environment with ttnn
    python examples/quickstart.py [input.nii.gz] [--variant total/fast] [--backend tt|cpu_fp32] [--profile fast]

Writes <out-dir>/quickstart.json (the JSON of POST /predict without the label map) and <out-dir>/quickstart.seg.nii.gz.
The default input is code/tt_totalseg/samples/totalseg_s0802_ct_3mm.nii.gz (TotalSegmentator dataset v2.0.1,
CC BY 4.0), found relative to this file; a path on the command line is relative to the current directory.
`--backend cpu_fp32` runs the fp32 CPU reference without a device.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("input", nargs="?", default=str(REPO / "code" / "tt_totalseg" / "samples" / "totalseg_s0802_ct_3mm.nii.gz"))
ap.add_argument("--variant", help="registry key (default: $TOTALSEG_VARIANT or total/fast)")
ap.add_argument("--backend", choices=["tt", "cpu_fp32"], help="default: $TOTALSEG_BACKEND or tt")
ap.add_argument("--profile", choices=["fast", "accurate"], help="default: $TOTALSEG_PROFILE or the package default")
ap.add_argument("--device-id", type=int, default=None)
ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up tile (useful on a simulator)")
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
ap.add_argument("--tag", default="totalseg", help="free text shown in the process list, to find this run by name")
args = ap.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# --- the model card snippet ----------------------------------------------------------------------------------------
from tt_totalseg import TotalSegmentator

with TotalSegmentator.from_pretrained(backend=args.backend, profile=args.profile, device_id=args.device_id,
                                      variant=args.variant, warmup=False if args.no_warmup else None) as model:
    out = model(args.input)                     # NIfTI path, NIfTI bytes, nibabel image or (array, affine)

for name, n in sorted(out.voxel_counts().items(), key=lambda kv: -kv[1])[:10]:
    print(f"{name:32s} {n:8d} voxels")
# ---------------------------------------------------------------------------------------------------------------------

(out_dir / "quickstart.json").write_text(json.dumps(out.to_dict(include_segmentation=False), indent=1) + "\n")
out.save(out_dir / "quickstart.seg.nii.gz")
print(f"{out.variant} on {out.backend}{f' ({out.profile})' if out.profile else ''}: {len(out.voxel_counts())} labels -> "
      f"{out_dir / 'quickstart.json'}, {out_dir / 'quickstart.seg.nii.gz'}  timing_ms={out.timing_ms}")
