"""Build code/tt_totalseg/samples/: a 3 mm int16 copy of one CC-BY-4.0 gate CT plus its fp32 CPU .reference.json.

  python code/scripts/make_samples.py

The sample is a modified work (resampled from 1.5 mm to 3 mm with TotalSegmentator's own change_spacing,
order 1, cast to int16) so it stays small; ATTRIBUTION.md states the change as CC BY 4.0 requires.
It is still a valid `TotalSegmentator --fast` input. The reference json records the label image
sha256 and per-class voxel counts from this repo's fp32 reference, plus the upstream CLI result.
"""
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from totalsegmentator.resampling import change_spacing

from tt_totalseg import config
from tt_totalseg.host.pipeline import segment
from tt_totalseg.reference.model import load_reference, make_patch_forward, set_deterministic

SUBJECT = "s0802"


def main() -> None:
    set_deterministic(8)
    src = nib.load(config.EVAL_DATA_DIR / SUBJECT / "ct.nii.gz")
    small = change_spacing(nib.Nifti1Image(src.get_fdata(), src.affine), [3.0, 3.0, 3.0], order=1, dtype=np.int16, nr_cpus=1)
    small = nib.Nifti1Image(np.asanyarray(small.dataobj).astype(np.int16), small.affine)
    out_dir = Path(__file__).resolve().parents[1] / "tt_totalseg" / "samples"
    out_dir.mkdir(exist_ok=True)
    ct_path = out_dir / f"totalseg_{SUBJECT}_ct_3mm.nii.gz"
    nib.save(small, ct_path)
    img = nib.load(ct_path)

    bundle = load_reference()
    labels = {v: k for k, v in bundle.dataset_json["labels"].items()}
    seg, prep = segment(img, bundle, make_patch_forward(bundle.network))
    pred = np.asanyarray(seg.dataobj).astype(np.uint8)
    counts = {labels[int(i)]: int(c) for i, c in zip(*np.unique(pred, return_counts=True)) if i != 0}

    with tempfile.TemporaryDirectory() as td:
        up_out = Path(td) / "up.nii.gz"
        subprocess.run([str(Path(sys.executable).parent / "TotalSegmentator"), "-i", str(ct_path), "-o", str(up_out),
                        "--ml", "--fast", "-ta", "total", "-d", "cpu", "-q"], check=True)
        up = np.asanyarray(nib.load(up_out).dataobj).astype(np.uint8)

    ref = {
        "input": ct_path.name,
        "input_sha256": hashlib.sha256(ct_path.read_bytes()).hexdigest(),
        "source": f"TotalSegmentator dataset v2.0.1 subject {SUBJECT} ({config.DATASET_RECORD}), CC BY 4.0, resampled to 3 mm",
        "task": "total --fast (Dataset297, 3 mm)", "backend": "cpu_fp32",
        "checkpoint_sha256": config.TOTAL_FAST.checkpoint_sha256,
        "output_shape": list(pred.shape), "output_affine": np.round(seg.affine, 6).tolist(),
        "label_image_sha256": hashlib.sha256(pred.tobytes()).hexdigest(),
        "n_labels": len(counts), "voxel_counts": counts,
        "network_input_shape": list(prep.data.shape[1:]),
        "upstream_cli_voxels_differing": int((up != pred).sum()),
    }
    (out_dir / f"totalseg_{SUBJECT}_ct_3mm.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
    seg_out = nib.Nifti1Image(pred, seg.affine)
    (out_dir / f"totalseg_{SUBJECT}_ct_3mm.reference.seg.nii.gz").write_bytes(gzip.compress(seg_out.to_bytes(), mtime=0))
    print(json.dumps({k: v for k, v in ref.items() if k != "voxel_counts"}, indent=1))
    assert ref["upstream_cli_voxels_differing"] == 0


if __name__ == "__main__":
    main()
