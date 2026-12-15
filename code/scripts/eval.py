"""Task-metric eval: per-organ Dice vs TotalSegmentator v2.0.1 ground truth on fixed GATE / HELD-OUT splits.

  python code/scripts/eval.py --backend cpu_fp32 --split all
  python code/scripts/eval.py --backend cpu_bf16 --split gate --compare-to eval/results_fp32_cpu.json
  python code/scripts/eval.py --backend tt --profile accurate --split gate --subjects s0802 --compare-to eval/results_fp32_cpu.json

A new backend plugs in through BACKENDS: a function taking the ReferenceBundle and returning a
PatchForward ([1,1,112,112,128] fp32 -> [1,118,112,112,128] fp32 logits). Everything else
(resampling, tiling, Gaussian blending, argmax, resample back) is the shared host pipeline.
The held-out split is never used to choose device precision.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import nibabel as nib
import numpy as np
import torch

from tt_totalseg import config
from tt_totalseg.host.pipeline import segment
from tt_totalseg.reference.model import PatchForward, ReferenceBundle, load_reference, make_patch_forward, set_deterministic


def _tt_backend(bundle: ReferenceBundle) -> PatchForward:
    from tt_totalseg.tt import make_tt_patch_forward  # phase 2: TTNN implementation
    return make_tt_patch_forward(bundle)


BACKENDS: Dict[str, Callable[[ReferenceBundle], PatchForward]] = {
    "cpu_fp32": lambda b: make_patch_forward(b.network, torch.float32),
    "cpu_bf16": lambda b: make_patch_forward(b.network, torch.bfloat16),
    "tt": _tt_backend,
}
PORT_ROOT = config.PORT_ROOT


def local_pred_dir(recorded: str) -> Path:
    """A results file's pred_dir, or, when that absolute path is from a different checkout or worktree, the same
    eval/preds/... directory under this checkout."""
    p = Path(recorded)
    parts = p.parts
    if p.is_dir() or "preds" not in parts or parts[parts.index("preds") - 1] != "eval":
        return p
    return PORT_ROOT.joinpath(*parts[parts.index("preds") - 1:])
def label_map_sha256(labels: np.ndarray) -> str:
    """sha256 of the label map's voxels as uint8, C order (the same digest as the API's label_image_sha256)."""
    return hashlib.sha256(np.ascontiguousarray(labels, dtype=np.uint8).tobytes()).hexdigest()


def reference_pred(other: dict, sid: str):
    """The reference run's label map for `sid`, checked against the sha256 its results file recorded. Older results
    recorded none; their map is used but marked unverified, so an agreement number says whether it can be re-checked."""
    arr = np.asanyarray(nib.load(local_pred_dir(other["pred_dir"]) / f"{sid}.nii.gz").dataobj)
    got, want = label_map_sha256(arr), other["subjects"][sid].get("label_map_sha256")
    if want is not None and got != want:
        raise RuntimeError(f"{sid}: reference label map in {other['pred_dir']} has sha256 {got}, but its results file "
                           f"recorded {want}; it is not the map those results describe")
    return arr, {"sha256": got, "verified": want is not None}


def provenance(root: Optional[Path] = None) -> dict:
    """The package checkout's commit and whether code/ differs from it; both None when `root` is not the top of a git
    checkout (a git archive, or an unpacked tree inside some other repository) or git is not installed."""
    root = (root or Path(__file__).resolve().parents[2]).resolve()
    git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()  # noqa: E731
    try:
        top = git("rev-parse", "--show-toplevel")
        if top and Path(top).resolve() == root:
            return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "code"))}
    except OSError:
        pass
    return {"git_commit": None, "git_dirty": None}


RESULT_NAMES = {"cpu_fp32": "results_fp32_cpu.json", "cpu_bf16": "results_bf16_cpu.json", "tt": "results_tt.json"}


def dice_per_class(pred: np.ndarray, subject_dir: Path, labels: Dict[str, int]) -> Dict[str, dict]:
    out = {}
    for name, idx in labels.items():
        gt = np.asanyarray(nib.load(subject_dir / "segmentations" / f"{name}.nii.gz").dataobj) > 0
        assert gt.shape == pred.shape, f"{name}: gt {gt.shape} vs pred {pred.shape}"
        p = pred == idx
        n_gt, n_p = int(gt.sum()), int(p.sum())
        inter = int(np.logical_and(gt, p).sum())
        out[name] = {"gt_voxels": n_gt, "pred_voxels": n_p,
                     "dice": (2 * inter / (n_gt + n_p)) if n_gt > 0 else None}
    return out


LARGE_ORGAN_VOXELS = 5000


def summarize(per_class: Dict[str, dict]) -> dict:
    """mean_dice_present counts every organ with any GT voxel, including FOV-edge slivers that score 0.
    mean_dice_gt5000 is the same over organs with > 5000 GT voxels (less noisy as a gate)."""
    present = [v["dice"] for v in per_class.values() if v["dice"] is not None]
    large = [v["dice"] for v in per_class.values() if v["gt_voxels"] > LARGE_ORGAN_VOXELS]
    return {"mean_dice_present": float(np.mean(present)), "n_present": len(present),
            "mean_dice_gt5000": float(np.mean(large)) if large else None, "n_gt5000": len(large),
            "false_positive_classes": sorted(k for k, v in per_class.items() if v["gt_voxels"] == 0 and v["pred_voxels"] > 0)}


def agreement(a: np.ndarray, b: np.ndarray, labels: Dict[str, int]) -> dict:
    """Prediction-vs-prediction agreement (e.g. bf16 vs fp32), independent of ground truth."""
    per = {}
    for name, idx in labels.items():
        pa, pb = a == idx, b == idx
        s = int(pa.sum()) + int(pb.sum())
        if s:
            per[name] = 2 * int(np.logical_and(pa, pb).sum()) / s
    return {"voxel_label_agreement": float((a == b).mean()),
            "mean_dice_vs_other": float(np.mean(list(per.values()))) if per else None,
            "min_dice_vs_other": min(per.values()) if per else None, "worst_classes": sorted(per, key=per.get)[:5],
            "dice_vs_other_per_class": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    ap.add_argument("--split", choices=["gate", "held_out", "all"], default="all")
    ap.add_argument("--compare-to", type=Path, help="results json of another backend; reports prediction agreement")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--subjects", help="comma-separated subset of the split (sim time); recorded in the output")
    ap.add_argument("--profile", choices=["fast", "accurate"], help="tt backend precision profile (tt/profiles.py)")
    args = ap.parse_args()
    if args.profile:
        os.environ["TT_TOTALSEG_PROFILE"] = args.profile

    set_deterministic(args.threads)
    splits = json.loads(config.SPLITS_JSON.read_text())
    subjects = [(s, sp) for sp in ("gate", "held_out") if args.split in (sp, "all") for s in splits[sp]]
    if args.subjects:
        keep = args.subjects.split(",")
        subjects = [(s, sp) for s, sp in subjects if s in keep]
    bundle = load_reference()
    labels = {k: v for k, v in bundle.dataset_json["labels"].items() if k != "background"}
    patch_forward = BACKENDS[args.backend](bundle)
    tag = args.backend + (f"_{args.profile}" if args.backend == "tt" and args.profile else "")
    pred_dir = config.PORT_ROOT / "eval" / "preds" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    other = json.loads(args.compare_to.read_text()) if args.compare_to else None

    results = {}
    for sid, split in subjects:
        sdir = config.EVAL_DATA_DIR / sid
        img = nib.load(sdir / "ct.nii.gz")
        load_before = os.getloadavg()
        t0 = time.perf_counter()
        seg_img, prep = segment(img, bundle, patch_forward)
        wall = time.perf_counter() - t0
        pred = np.asanyarray(seg_img.dataobj)
        nib.save(seg_img, pred_dir / f"{sid}.nii.gz")
        per_class = dice_per_class(pred, sdir, labels)
        entry = {"split": split, "ct_shape": list(img.shape),
                 "ct_spacing_mm": [round(float(z), 4) for z in img.header.get_zooms()],
                 "network_input_shape": list(prep.data.shape[1:]),
                 "seconds_wall": round(wall, 2), "seconds_by_stage": {k: round(v, 2) for k, v in prep.timings_s.items()},
                 "loadavg_1m_before_after": [round(load_before[0], 1), round(os.getloadavg()[0], 1)],
                 **summarize(per_class), "per_class": per_class}
        entry["label_map_sha256"] = label_map_sha256(pred)
        if other and sid in other["subjects"]:
            other_pred, ref = reference_pred(other, sid)
            entry["agreement_vs_" + other["backend"]] = {**agreement(pred, other_pred, labels), "reference_label_map": ref}
            entry["mean_dice_delta_vs_" + other["backend"]] = entry["mean_dice_present"] - other["subjects"][sid]["mean_dice_present"]
        results[sid] = entry
        print(f"{sid} [{split}] mean Dice {entry['mean_dice_present']:.4f} over {entry['n_present']} organs, "
              f"{wall:.1f}s, load {entry['loadavg_1m_before_after']}", flush=True)

    split_summary = {}
    for sp in ("gate", "held_out"):
        vals = [r["mean_dice_present"] for r in results.values() if r["split"] == sp]
        if vals:
            split_summary[sp] = {"mean_of_subject_mean_dice": float(np.mean(vals)), "n_subjects": len(vals),
                                 "seconds_wall_mean": float(np.mean([r["seconds_wall"] for r in results.values() if r["split"] == sp]))}
    out = {"backend": args.backend, "profile": args.profile, "split": args.split, "subjects_run": [s for s, _ in subjects],
           "pred_dir": str(pred_dir), "provenance": provenance(),
           "command": " ".join([Path(sys.executable).name] + sys.argv),
           "host": {"machine": platform.machine(), "platform": platform.platform(), "torch": torch.__version__,
                    "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count()},
           "weights": {"url": config.TOTAL_FAST.url, "checkpoint_sha256": config.TOTAL_FAST.checkpoint_sha256},
           "pipeline": {"target_spacing_mm": config.TARGET_SPACING_MM, "tile_step_size": config.TILE_STEP_SIZE,
                        "gaussian": config.USE_GAUSSIAN, "mirroring": config.USE_MIRRORING,
                        "patch_size": bundle.patch_size, "accumulator": "fp16 (as upstream nnU-Net 2.8.1)"},
           "summary": split_summary, "subjects": results}
    name = RESULT_NAMES[args.backend].replace(".json", f"_{args.profile}.json") if tag != args.backend else RESULT_NAMES[args.backend]
    if args.split != "all":
        name = name.replace(".json", f"_{args.split}.json")
    if args.subjects:
        name = name.replace(".json", "_" + "_".join(s for s, _ in subjects) + ".json")
    path = config.PORT_ROOT / "eval" / name
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(split_summary, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
