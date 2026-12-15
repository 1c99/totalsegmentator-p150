"""Per-organ Dice for any registry variant on the fixed GATE / HELD-OUT splits: the fp32 CPU reference, or the
TT engine (the served API's network factory) compared with an fp32 CPU run of the same subjects.

  python code/scripts/eval_variants.py --variant total_v3/fast --split all
  python code/scripts/eval_variants.py --variant total_mr/fast --data mr --split all
  python code/scripts/eval_variants.py --variant total/fastest --subjects s0802 --backend tt --profile fast \
      --compare-to eval/variants/results_total_fastest_s0802.json [--neg-control]

--neg-control runs the device with the last transposed conv's taps mirrored; it must fail the variant gates.

  python code/scripts/eval_variants.py --variant vertebrae_mr --data mr --sample mr_spine ...   # specialist sample, no GT
  python code/scripts/eval_variants.py --variant total/default --subjects s0802 --backend tt --profile accurate \
      --part 291:nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres [--fold N] --out <unit>.json
  python code/scripts/eval_variants.py ... --dry-run          # preprocess and print the tile plan; no device, no output

--part runs one model part (one fold of it with --fold) and saves its fp16 sliding-window logits next to --out
(<stem>.logits.npy) with a unit JSON at --out; packaging/harvest_e2e.py combines the units of a variant through
segment_variant. A --sample image (code/tt_totalseg/specialist_samples.json, sha256-checked) has no ground truth, so
only the agreement with an fp32 run of the same sample is scored.

CT variants use the phase-1 CT splits (TotalSegmentator v2.0.1, eval_splits.json); MR variants use the MR
splits (TotalSegmentator MRI v3.0.0, eval_splits_mr.json). Predictions are scored against ground truth by
class name through LABEL_MAP (identity unless listed there). Classes the variant predicts that have no
ground-truth file, and ground-truth classes the variant does not predict, are left out of the mean and
listed in the result. The metric matches phase-1 eval.py (mean Dice over present classes) plus a
voxel-floored mean (ground truth >= 5000 voxels).
"""
import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np
import torch

from tt_totalseg import config  # noqa: E402
from tt_totalseg.host.sliding_window import plan_tiles, sliding_window_logits  # noqa: E402
from tt_totalseg.host.variant_pipeline import fold_forward, load_part, preprocess_part, resample_input, segment_variant  # noqa: E402
from tt_totalseg.reference.model import set_deterministic  # noqa: E402
from tt_totalseg.variants.registry import load_registry  # noqa: E402

DATASETS = {
    "ct": {"splits": config.SPLITS_JSON, "root": config.EVAL_DATA_DIR, "image": "ct.nii.gz"},
    "mr": {"splits": config.PORT_ROOT / "code" / "tt_totalseg" / "eval_splits_mr.json", "root": config.DATA_ROOT / "eval_mr",
           "image": "mri.nii.gz"},
}
# Ground-truth name -> predicted class names whose union is scored against it. v1 had no single `heart`
# class; its five heart parts union to the v2 `heart` region (derived, reported separately).
LABEL_MAP = {"total_v1": {"heart": ["heart_myocardium", "heart_atrium_left", "heart_atrium_right",
                                    "heart_ventricle_left", "heart_ventricle_right"]}}
VOXEL_FLOOR = 5000
SAMPLES_JSON = config.PORT_ROOT / "code" / "tt_totalseg" / "specialist_samples.json"
SAMPLE_DIR = config.DATA_ROOT / "specialist_samples"
OUT_DIR = config.PORT_ROOT / "eval" / "variants"
SIM_OUT_DIR = config.PORT_ROOT / "eval" / "sim" / "variants"
PREDS_DIR = config.PORT_ROOT / "eval" / "preds" / "variants"

_spec = importlib.util.spec_from_file_location("ts_eval_script", Path(__file__).with_name("eval.py"))
_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval)
agreement, label_map_sha256, provenance, reference_pred = (_eval.agreement, _eval.label_map_sha256, _eval.provenance,
                                                          _eval.reference_pred)


def compare(pred: np.ndarray, other: dict, sid: str, output_classes: Dict[int, str], mean_dice) -> dict:
    """Agreement with the reference run's map of `sid` (sha256-checked) and the mean-Dice delta when both have one."""
    other_pred, ref = reference_pred(other, sid)
    out = {"agreement_vs_" + other["backend"]: {**agreement(pred, other_pred, {n: i for i, n in output_classes.items()}),
                                                "reference_label_map": ref}}
    if mean_dice is not None and other["subjects"][sid].get("mean_dice_present") is not None:
        out["mean_dice_delta_vs_" + other["backend"]] = mean_dice - other["subjects"][sid]["mean_dice_present"]
    return out


def mirror_last_upsample(net: torch.nn.Module) -> torch.nn.Module:
    """Negative control: a copy of `net` whose last transposed conv applies its taps in mirrored order."""
    bad = copy.deepcopy(net)
    t = bad.decoder.transpconvs[-1]
    with torch.no_grad():
        t.weight.copy_(t.weight.flip(2, 3, 4))
    return bad


def results_path(args, tag: str) -> Path:
    if getattr(args, "out", None):
        return args.out
    if args.backend == "cpu_fp32":
        suffix = "" if args.split == "all" and not args.subjects else "_" + (args.split if not args.subjects else "_".join(args.subjects))
        return OUT_DIR / f"results_{tag}{suffix}.json"
    subj = "_".join(args.subjects) if args.subjects else args.split
    return SIM_OUT_DIR / f"results_{args.backend}_{args.profile}_{tag}_{subj}{'_negctl' if args.neg_control else ''}.json"


def write_json(path: Path, obj) -> None:
    """Write-then-rename: a run killed mid-write leaves no results file, so a re-launch of its job is not refused."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def pred_dir_for(args, tag: str) -> Path:
    """Where the label maps go. A device run's are named by its results file, so no two device runs share them."""
    if getattr(args, "out", None):
        return args.out.parent / f"{args.out.stem}_preds"
    if args.backend == "cpu_fp32":
        return PREDS_DIR / tag
    return PREDS_DIR / results_path(args, tag).stem


def _fused_norm(args):
    """The norm path the tt networks of this run were built with (None for the CPU reference)."""
    if args.backend != "tt":
        return None
    from tt_totalseg.tt.profiles import get_profile
    return get_profile(args.profile).fused_norm


def tt_forward_factory(registry, variant_name: str, profile: str, neg_control: bool):
    """The served API's network factory (TotalSegmentator._forward_factory) on the open device."""
    from tt_totalseg.api import TotalSegmentator
    from tt_totalseg.tt import open_device
    model = TotalSegmentator(registry, None, "tt", profile, 0, variant_name)
    model._device = open_device(0)

    def factory(part):
        base = model._forward_factory(part)
        return (lambda net: base(mirror_last_upsample(net))) if neg_control else base
    return factory


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--data", choices=sorted(DATASETS), default="ct")
    ap.add_argument("--split", choices=["gate", "held_out", "all"], default="all")
    ap.add_argument("--subjects", nargs="*", help="override: score only these subject ids")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--backend", choices=["cpu_fp32", "tt"], default="cpu_fp32")
    ap.add_argument("--profile", choices=["fast", "accurate"], help="tt precision profile (tt/profiles.py)")
    ap.add_argument("--compare-to", type=Path, help="results json of an fp32 CPU run; adds agreement with its maps")
    ap.add_argument("--neg-control", action="store_true", help="tt: mirror the last transposed conv's taps")
    ap.add_argument("--out", type=Path, help="results json to write; a device run refuses any existing file, so a p150 "
                    "rerun next to the ttsim gate source needs a new one")
    ap.add_argument("--sample", help="a specialist_samples.json key: score that image (no ground truth) instead of a split")
    ap.add_argument("--part", help="run one model part (registry key) and save its logits as a unit; needs --out")
    ap.add_argument("--fold", type=int, help="with --part: run one fold of a multi-fold part")
    ap.add_argument("--dry-run", action="store_true", help="preprocess, print the tile plan per part, write nothing")
    args = ap.parse_args(argv)
    if args.out:
        args.out = args.out.absolute()   # results record pred_dir from it; readers run from other directories
    if args.sample:
        if args.subjects:
            ap.error("--sample replaces --subjects")
        args.subjects = [args.sample]
    if args.part and not args.out:
        ap.error("--part needs --out")
    if args.fold is not None and not args.part:
        ap.error("--fold needs --part")
    if args.part and len(args.subjects or []) != 1:
        ap.error("--part runs one subject: pass --subjects S or --sample K")
    if args.backend == "tt" and not args.profile:
        ap.error("--backend tt needs --profile")
    if args.neg_control and args.backend != "tt":
        ap.error("--neg-control is a device run")
    tag = args.variant.replace("/", "_").replace(":", "_")
    target = results_path(args, tag)
    if args.backend == "tt" and target.exists():
        ap.error(f"{target} exists (it may be the device result a frozen variant gate was copied from): "
                 "pass --out naming a new file")
    return args


def score(pred: np.ndarray, subject_dir, output_classes: Dict[int, str], task: str) -> dict:
    gt_names = sorted(p.name[:-7] for p in (subject_dir / "segmentations").glob("*.nii.gz")) if subject_dir else []
    pred_idx = {n: [i] for i, n in output_classes.items()}
    derived = {}
    for gt_name, parts in LABEL_MAP.get(task, {}).items():
        derived[gt_name] = [i for i, n in output_classes.items() if n in parts]
    per = {}
    for name in gt_names:
        idx = pred_idx.get(name) or derived.get(name)
        if not idx:
            continue
        gt = np.asanyarray(nib.load(subject_dir / "segmentations" / f"{name}.nii.gz").dataobj) > 0
        assert gt.shape == pred.shape, f"{name}: gt {gt.shape} vs pred {pred.shape}"
        p = np.isin(pred, idx)
        n_gt, n_p, inter = int(gt.sum()), int(p.sum()), int(np.logical_and(gt, p).sum())
        per[name] = {"gt_voxels": n_gt, "pred_voxels": n_p, "dice": (2 * inter / (n_gt + n_p)) if n_gt else None,
                     "derived_from": [output_classes[i] for i in idx] if name in derived and name not in pred_idx else None}
    direct = [v["dice"] for v in per.values() if v["dice"] is not None and v["derived_from"] is None]
    floored = [v["dice"] for v in per.values() if v["dice"] is not None and v["derived_from"] is None and v["gt_voxels"] >= VOXEL_FLOOR]
    return {"mean_dice_present": float(np.mean(direct)) if direct else None, "n_present": len(direct),
            f"mean_dice_present_gt_ge_{VOXEL_FLOOR}": float(np.mean(floored)) if floored else None, f"n_gt_ge_{VOXEL_FLOOR}": len(floored),
            "derived": {k: v for k, v in per.items() if v["derived_from"]},
            "predicted_without_gt": sorted(set(output_classes.values()) - set(gt_names)),
            "gt_not_predicted": sorted(set(gt_names) - set(per)),
            "per_class": per}


def load_image(args, ds, sid):
    """(image, subject dir with segmentations/ or None for a specialist sample)."""
    if args.sample:
        meta = json.loads(SAMPLES_JSON.read_text())[args.sample]
        path = SAMPLE_DIR / meta["file"]
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != meta["sha256"]:
            raise RuntimeError(f"{path}: sha256 {got}, specialist_samples.json records {meta['sha256']}")
        return nib.load(path), None
    sdir = ds["root"] / sid
    return nib.load(sdir / ds["image"]), sdir


def unit_part(v, key: str, fold):
    """The registry part `key` of `v`, restricted to `fold` when given."""
    part = next((p for p in v.parts if p.key == key), None)
    if part is None:
        raise SystemExit(f"{v.name} has no part {key}; parts: {[p.key for p in v.parts]}")
    if fold is None:
        if len(part.folds) > 1:
            raise SystemExit(f"{key} has folds {part.folds}: pass --fold")
        return part
    if fold not in part.folds:
        raise SystemExit(f"{key} has folds {part.folds}, not {fold}")
    return dataclasses.replace(part, checkpoints=tuple(c for c in part.checkpoints if c.fold == fold))


def dry_run(args, v, reg, ds, subjects) -> None:
    for sid, _ in subjects:
        img, _ = load_image(args, ds, sid)
        _, img_rsp = resample_input(img, v)
        for p in v.parts:
            if args.part and p.key != args.part:
                continue
            rt = load_part(reg, p)
            data, _ = preprocess_part(img_rsp, rt)
            plan = plan_tiles(data.shape[1:], p.patch_size, v.step_size)
            print("DRYRUN " + json.dumps({"variant": v.name, "subject": sid, "part": p.key, "folds": p.folds,
                                          "network_input_shape": list(data.shape[1:]), "patch_size": list(p.patch_size),
                                          "tiles": len(plan.slicers)}), flush=True)


def run_unit(args, v, reg, ds, sid) -> None:
    """One part (one fold) on the backend: the logits segment_variant's window would compute for it, saved fp16."""
    part = unit_part(v, args.part, args.fold)
    factory = tt_forward_factory(reg, v.name, args.profile, args.neg_control) if args.backend == "tt" else (lambda p: None)
    t0 = time.perf_counter()
    rt = load_part(reg, part, factory(part))
    load_s = time.perf_counter() - t0
    img, _ = load_image(args, ds, sid)
    t0 = time.perf_counter()
    _, img_rsp = resample_input(img, v)
    data, _ = preprocess_part(img_rsp, rt)
    logits = sliding_window_logits(data, fold_forward(rt, rt.forwards[0]), part.patch_size, rt.num_classes,
                                   v.step_size, True, torch.half)
    wall = time.perf_counter() - t0
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"{part.key} fold {part.folds[0]}: logits are not finite")
    arr = logits.numpy()
    npy = args.out.with_suffix(".logits.npy")
    tmp = npy.with_name(npy.name + ".tmp")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        np.save(f, arr)
    tmp.replace(npy)
    out = {"variant": v.name, "data": args.data, "subject": sid, "sample": args.sample, "part": part.key,
           "fold": args.fold, "folds_of_part": [c.fold for c in next(p for p in v.parts if p.key == part.key).checkpoints],
           "backend": args.backend, "profile": args.profile, "fused_norm": _fused_norm(args),
           "neg_control": "decoder.transpconvs[-1] taps mirrored" if args.neg_control else None,
           "network_input_shape": list(data.shape[1:]), "tiles": len(plan_tiles(data.shape[1:], part.patch_size, v.step_size).slicers),
           "logits": npy.name, "logits_shape": list(arr.shape), "logits_dtype": str(arr.dtype),
           "logits_sha256": hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
           "seconds_wall": round(wall, 1), "model_load_seconds": round(load_s, 1), "provenance": provenance(),
           "command": " ".join([Path(sys.executable).name] + sys.argv)}
    write_json(args.out, out)
    print(f"{v.name} {part.key} fold {args.fold} {sid}: {out['tiles']} tiles, {wall:.1f}s; wrote {args.out}", flush=True)


def main() -> None:
    args = parse_args()
    set_deterministic(args.threads)
    ds = DATASETS[args.data]
    if args.sample:
        subjects = [(args.sample, "sample")]
    else:
        splits = json.loads(ds["splits"].read_text())
        subjects = [(s, sp) for sp in ("gate", "held_out") if args.split in (sp, "all") for s in splits[sp]]
        if args.subjects:
            subjects = [(s, sp) for s, sp in subjects if s in args.subjects]
    if args.subjects and len(subjects) != len(args.subjects):
        raise SystemExit(f"subjects {args.subjects} not all in the {args.data} splits")
    reg = load_registry()
    v = reg.variant(args.variant)
    assert (v.modality == "MR") == (args.data == "mr"), f"{v.name} is {v.modality}; use --data {'mr' if v.modality == 'MR' else 'ct'}"
    if args.dry_run:
        return dry_run(args, v, reg, ds, subjects)
    if args.part:
        return run_unit(args, v, reg, ds, subjects[0][0])
    t0 = time.perf_counter()
    factory = tt_forward_factory(reg, v.name, args.profile, args.neg_control) if args.backend == "tt" else (lambda p: None)
    runtimes = [load_part(reg, p, factory(p)) for p in v.parts]
    load_s = time.perf_counter() - t0
    other = json.loads(args.compare_to.read_text()) if args.compare_to else None
    tag = v.name.replace("/", "_").replace(":", "_")
    pred_dir = pred_dir_for(args, tag)
    if args.backend == "tt":
        shutil.rmtree(pred_dir, ignore_errors=True)   # no results file names these maps: an interrupted run's partials
    pred_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for sid, split in subjects:
        img, sdir = load_image(args, ds, sid)
        load_before = os.getloadavg()
        t0 = time.perf_counter()
        r = segment_variant(img, v, runtimes)
        wall = time.perf_counter() - t0
        pred = np.asanyarray(r.seg.dataobj)
        nib.save(r.seg, pred_dir / f"{sid}.nii.gz")
        entry = {"split": split, "image_shape": list(img.shape), "network_input_shapes": r.network_input_shapes,
                 "seconds_wall": round(wall, 1), "seconds_by_stage": {k: round(t, 1) for k, t in r.timings_s.items()},
                 "loadavg_1m_before_after": [round(load_before[0], 1), round(os.getloadavg()[0], 1)],
                 "label_map_sha256": label_map_sha256(pred), **score(pred, sdir, v.output_classes, v.task)}
        if other and sid in other["subjects"]:
            entry.update(compare(pred, other, sid, v.output_classes, entry["mean_dice_present"]))
        results[sid] = entry
        print(f"{v.name} {sid} [{split}] mean Dice {entry['mean_dice_present']} over {entry['n_present']} classes "
              f"(>= {VOXEL_FLOOR} vox: {entry[f'mean_dice_present_gt_ge_{VOXEL_FLOOR}']}), {wall:.1f}s, load {entry['loadavg_1m_before_after']}", flush=True)
    summary = {}
    for sp in ("gate", "held_out"):
        rs = [r for r in results.values() if r["split"] == sp and r["mean_dice_present"] is not None]
        if rs:
            summary[sp] = {"mean_of_subject_mean_dice": float(np.mean([r["mean_dice_present"] for r in rs])),
                           f"mean_of_subject_mean_dice_gt_ge_{VOXEL_FLOOR}": float(np.mean([r[f"mean_dice_present_gt_ge_{VOXEL_FLOOR}"] for r in rs])),
                           "n_subjects": len(rs), "seconds_wall_mean": float(np.mean([r["seconds_wall"] for r in rs]))}
    out = {"variant": v.name, "data": args.data, "split": args.split, "pred_dir": str(pred_dir), "backend": args.backend,
           "profile": args.profile, "fused_norm": _fused_norm(args), "neg_control": "decoder.transpconvs[-1] taps mirrored" if args.neg_control else None,
           "provenance": provenance(), "compare_to": str(args.compare_to) if args.compare_to else None,
           "command": " ".join([Path(sys.executable).name] + sys.argv), "model_load_seconds": round(load_s, 1),
           "parts": [{"key": p.key, "url": p.url, "zip_sha256": p.zip_sha256, "folds": p.folds,
                      "checkpoint_sha256": [c.sha256 for c in p.checkpoints]} for p in v.parts],
           "pipeline": {"resample_mm_xyz": v.resample_mm_xyz, "step_size": v.step_size, "input_resampling_order": v.raw["input_resampling_order"],
                        "tta": False, "gaussian": True, "accumulator": "fp16 (as upstream nnU-Net 2.8.1)",
                        "aggregation": "softmax" if v.parts[0].is_v1 else "logits"},
           "label_map": LABEL_MAP.get(v.task, {}),
           "host": {"machine": platform.machine(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count()},
           "summary": summary, "subjects": results}
    path = results_path(args, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    print(json.dumps(summary, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
