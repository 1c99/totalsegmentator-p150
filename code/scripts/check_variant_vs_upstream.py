"""Prove host/variant_pipeline.py reproduces the upstream TotalSegmentator CLI voxel for voxel for one variant.

  python code/scripts/check_variant_vs_upstream.py --variant total_mr/default --image $DATA/eval_mr/s1204/mri.nii.gz

Writes eval/upstream/<tag>_<variant>.nii.gz (the CLI output) and eval/upstream_parity_<tag>_<variant>.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from tt_totalseg import config
from tt_totalseg.host.variant_pipeline import load_part, segment_variant
from tt_totalseg.reference.model import set_deterministic
from tt_totalseg.variants.registry import load_registry


def cli_args(v) -> list:
    args = ["-ta", v.task]
    args += {"fast": ["--fast"], "fastest": ["--fastest"]}.get(v.sub_mode, [])
    if v.model_size == "small":
        args += ["-ms", "small"]
    return args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--reuse-upstream", action="store_true")
    args = ap.parse_args()
    reg = load_registry()
    v = reg.variant(args.variant)
    assert v.generation != "v1", "TotalSegmentator 2.18.0 cannot run v1 models"
    tag = f"{args.image.parent.name}_{v.name.replace('/', '_').replace(':', '_')}"
    up_path = config.PORT_ROOT / "eval" / "upstream" / f"{tag}.nii.gz"
    up_path.parent.mkdir(parents=True, exist_ok=True)
    up_s = None
    if not (args.reuse_upstream and up_path.exists()):
        cmd = [str(Path(sys.executable).parent / "TotalSegmentator"), "-i", str(args.image), "-o", str(up_path),
               "--ml", "-d", "cpu", *cli_args(v)]
        print(" ".join(cmd), flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        up_s = round(time.perf_counter() - t0, 1)

    set_deterministic(8)
    rts = [load_part(reg, p) for p in v.parts]
    img = nib.load(args.image)
    t0 = time.perf_counter()
    r = segment_variant(img, v, rts)
    ours_s = time.perf_counter() - t0
    ours = np.asanyarray(r.seg.dataobj)
    up_img = nib.load(up_path)
    up = np.asanyarray(up_img.dataobj).astype(np.uint8)
    report = {"variant": v.name, "image": str(args.image), "upstream_cli": " ".join(cli_args(v)), "upstream_output": str(up_path),
              "shape_equal": list(ours.shape) == list(up.shape),
              "affine_max_abs_diff": float(np.abs(r.seg.affine - up_img.affine).max()), "voxels": int(up.size),
              "voxels_differing": int((ours != up).sum()) if ours.shape == up.shape else None,
              "labels_upstream": int(len(np.unique(up))), "labels_ours": int(len(np.unique(ours))),
              "network_input_shapes": r.network_input_shapes, "upstream_seconds": up_s, "ours_seconds": round(ours_s, 1),
              "ours_seconds_by_stage": {k: round(t, 1) for k, t in r.timings_s.items()}}
    report["voxel_identical"] = report["shape_equal"] and report["voxels_differing"] == 0
    out = config.PORT_ROOT / "eval" / f"upstream_parity_{tag}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    assert report["voxel_identical"], "variant pipeline diverges from upstream"


if __name__ == "__main__":
    main()
