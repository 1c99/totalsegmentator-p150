"""Prove the in-memory host pipeline + fp32 reference reproduces upstream `TotalSegmentator --fast -ta total`
voxel for voxel on a real CT. Writes eval/upstream_parity.json.

  python code/scripts/check_vs_upstream.py --subject s0802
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
from tt_totalseg.host.pipeline import segment
from tt_totalseg.reference.model import load_reference, make_patch_forward, set_deterministic


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="s0802")
    ap.add_argument("--ct", type=Path, help="any CT NIfTI; defaults to the eval subject's ct.nii.gz")
    ap.add_argument("--reuse-upstream", action="store_true", help="reuse an existing upstream output")
    args = ap.parse_args()
    ct = args.ct or config.EVAL_DATA_DIR / args.subject / "ct.nii.gz"
    tag = args.subject if args.ct is None else ct.name.split(".")[0]
    up_path = config.PORT_ROOT / "eval" / "upstream" / f"{tag}_total_fast.nii.gz"
    up_path.parent.mkdir(parents=True, exist_ok=True)
    if not (args.reuse_upstream and up_path.exists()):
        cmd = [str(Path(sys.executable).parent / "TotalSegmentator"), "-i", str(ct), "-o", str(up_path),
               "--ml", "--fast", "-ta", "total", "-d", "cpu"]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"upstream CLI {time.perf_counter() - t0:.1f}s")

    set_deterministic(8)
    bundle = load_reference()
    img = nib.load(ct)
    t0 = time.perf_counter()
    ours_img, prep = segment(img, bundle, make_patch_forward(bundle.network))
    ours_s = time.perf_counter() - t0
    ours = np.asanyarray(ours_img.dataobj)
    up_img = nib.load(up_path)
    up = np.asanyarray(up_img.dataobj).astype(np.uint8)
    report = {
        "ct": str(ct), "upstream_output": str(up_path),
        "shape_equal": list(ours.shape) == list(up.shape),
        "affine_max_abs_diff": float(np.abs(ours_img.affine - up_img.affine).max()),
        "voxels": int(up.size),
        "voxels_differing": int((ours != up).sum()) if ours.shape == up.shape else None,
        "labels_upstream": int(len(np.unique(up))), "labels_ours": int(len(np.unique(ours))),
        "network_input_shape": list(prep.data.shape[1:]),
        "ours_seconds": round(ours_s, 2), "ours_seconds_by_stage": {k: round(v, 2) for k, v in prep.timings_s.items()},
    }
    report["voxel_identical"] = report["shape_equal"] and report["voxels_differing"] == 0
    out = config.PORT_ROOT / "eval" / f"upstream_parity_{tag}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    assert report["voxel_identical"], "host pipeline diverges from upstream"


if __name__ == "__main__":
    main()
