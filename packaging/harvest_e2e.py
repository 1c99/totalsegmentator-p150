#!/usr/bin/env python3
"""Turn finished end-to-end ttsim jobs (jobs/totalseg_e2e.json, logs in eval/logs/sim/e2e) into committed evidence:
eval/sim/variants/results_tt_<profile>_<tag>_<subject>[_negctl|_rerun1].json, in the format freeze_variant_gates.py
and test_e2e_variants_gates.py read.

    .venv/bin/python packaging/harvest_e2e.py            # state of every run; writes the ones that are ready
    .venv/bin/python packaging/harvest_e2e.py --check    # state only, writes nothing

A run is one (variant, profile, subject, negative control or not). A whole-variant job is ready when it exited 0; an
ensemble run when every unit did. A negative-control unit replaces the clean unit of the same part and profile. Units
are combined through segment_variant (the served combine) with the saved logits in place of the sliding window, so the
label map is the one a single device process would have written. Metrics against the fp32 CPU run of the same variant
and subject (eval/variants/results_<tag>_<subject>.json, label map sha256-checked): voxel label agreement, per-class
Dice(tt, fp32), and the ground-truth mean-Dice delta with its per-class deltas. An existing result file is never
overwritten.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
_spec = importlib.util.spec_from_file_location("ts_eval_variants_harvest", ROOT / "code" / "scripts" / "eval_variants.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

META = ROOT / "jobs" / "totalseg_e2e.json"
LOGDIR = ROOT / "eval" / "logs" / "sim" / "e2e"
RAW_DIR = ROOT / "eval" / "preds" / "e2e_raw"
COMBINED_DIR = ROOT / "eval" / "preds" / "e2e_combined"
OUT_DIR = ROOT / "eval" / "sim" / "variants"
REF_DIR = ROOT / "eval" / "variants"
Unit = Tuple[Optional[str], Optional[int]]   # (part key or None for a whole-variant job, fold or None)


@dataclass
class Group:
    variant: str
    profile: str
    subject: str
    neg_control: bool
    rerun: bool
    units: Dict[Unit, str] = field(default_factory=dict)   # unit -> job id
    missing: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.missing and not self.failed


def _exit(logdir: Path, jid: str) -> Optional[str]:
    p = Path(logdir) / f"{jid}.log.exit"
    return p.read_text().strip() if p.exists() else None


def groups(jobs: List[dict], logdir: Path, parts: Dict[str, List[str]]) -> List[Group]:
    """Runs of the job table. parts: variant -> its part keys, to check an ensemble's clean units are all listed."""
    clean: Dict[tuple, Dict[Unit, str]] = {}
    negs: Dict[tuple, Dict[Unit, str]] = {}
    for j in jobs:
        key = (j["variant"], j["profile"], j["subject"], j["rerun"])
        (negs if j["neg_control"] else clean).setdefault(key, {})[(j["part"], j["fold"])] = j["id"]
    out = []
    for key, units in clean.items():
        out.append(Group(*key[:3], neg_control=False, rerun=key[3], units=dict(units)))
    for key, units in negs.items():
        base = dict(clean.get(key, {}))
        if (None, None) not in units:
            for u in list(base):
                if u[0] in {p for p, _ in units}:
                    del base[u]
        out.append(Group(*key[:3], neg_control=True, rerun=key[3], units={**base, **units}))
    for g in out:
        listed = {p for p, _ in g.units}
        if listed != {None} and listed != set(parts.get(g.variant, listed)):
            g.missing.append(f"units not in the job table: {sorted(set(parts[g.variant]) - listed)}")
        for jid in g.units.values():
            code = _exit(logdir, jid)
            if code is None:
                g.missing.append(jid)
            elif code != "0":
                g.failed.append(jid)
    return out


def unit_window(units: Dict[Tuple[str, int], torch.Tensor]):
    """segment_variant's window: the saved logits of (part key, fold index) instead of running the sliding window."""
    def window(part_key, fold, data, f, patch_size, num_classes, step, use_gaussian, accum_dtype):
        t = units[(part_key, fold)]
        if tuple(t.shape) != (num_classes, *data.shape[1:]):
            raise ValueError(f"{part_key} fold {fold}: saved logits {tuple(t.shape)}, the window needs "
                             f"{(num_classes, *data.shape[1:])}")
        return t
    return window


def metrics(pred: np.ndarray, ref: dict, sid: str, output_classes: Dict[int, str], entry: dict) -> dict:
    out = ev.compare(pred, ref, sid, output_classes, entry["mean_dice_present"])
    rpc = ref["subjects"][sid].get("per_class", {})
    out["gt_dice_delta_vs_cpu_fp32_per_class"] = {
        c: v["dice"] - rpc[c]["dice"] for c, v in entry.get("per_class", {}).items()
        if v.get("dice") is not None and rpc.get(c, {}).get("dice") is not None}
    return out


def result_name(g) -> str:
    tag = g.variant.replace("/", "_").replace(":", "_")
    return f"results_tt_{g.profile}_{tag}_{g.subject}{'_negctl' if g.neg_control else ''}{'_rerun1' if g.rerun else ''}.json"


def _job_by_id(jobs):
    return {j["id"]: j for j in jobs}


def _args_for(j: dict):
    return SimpleNamespace(sample=j["sample"], data=j["data"])


def _load_unit(jid: str, raw_dir: Path = RAW_DIR) -> Tuple[dict, torch.Tensor]:
    meta = json.loads((raw_dir / f"{jid}.json").read_text())
    arr = np.load(raw_dir / meta["logits"])
    got = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    if got != meta["logits_sha256"]:
        raise RuntimeError(f"{jid}: logits sha256 {got}, its unit JSON records {meta['logits_sha256']}")
    return meta, torch.from_numpy(arr)


def build_result(g: Group, jobs: Dict[str, dict], reg, ref: dict, raw_dir: Path = RAW_DIR,
                 combined_dir: Path = COMBINED_DIR, compare_to: Optional[Path] = None) -> dict:
    j0 = jobs[next(iter(g.units.values()))]
    v = reg.variant(g.variant)
    if (None, None) in g.units:
        res = json.loads((raw_dir / f"{g.units[(None, None)]}.json").read_text())
        pred = np.asanyarray(nib.load(Path(res["pred_dir"]) / f"{g.subject}.nii.gz").dataobj)
        entry = res["subjects"][g.subject]
        if entry["label_map_sha256"] != ev.label_map_sha256(pred):
            raise RuntimeError(f"{g.units[(None, None)]}: label map does not match its results file")
        res["job_ids"] = [g.units[(None, None)]]
    else:
        from tt_totalseg.host.variant_pipeline import load_part, segment_variant
        img, sdir = ev.load_image(_args_for(j0), ev.DATASETS[j0["data"]], g.subject)
        metas, tensors = [], {}
        for (part, fold), jid in g.units.items():
            meta, t = _load_unit(jid, raw_dir)
            p = next(p for p in v.parts if p.key == part)
            tensors[(part, 0 if fold is None else p.folds.index(fold))] = t
            metas.append({"job_id": jid, **{k: meta[k] for k in ("part", "fold", "neg_control", "network_input_shape", "tiles",
                                                                 "logits_sha256", "seconds_wall", "provenance", "command")}})
        runtimes = [load_part(reg, p) for p in v.parts]
        r = segment_variant(img, v, runtimes, window=unit_window(tensors))
        pred = np.asanyarray(r.seg.dataobj)
        pred_dir = combined_dir / Path(result_name(g)).stem
        pred_dir.mkdir(parents=True, exist_ok=True)
        nib.save(r.seg, pred_dir / f"{g.subject}.nii.gz")
        commits = sorted({m["provenance"]["git_commit"] for m in metas})
        entry = {"split": "sample" if j0["sample"] else None, "image_shape": list(img.shape),
                 "network_input_shapes": r.network_input_shapes,
                 "seconds_wall": round(sum(m["seconds_wall"] for m in metas), 1),
                 "seconds_wall_note": "sum of the units' device sliding-window wall times; the host combine is not counted",
                 "label_map_sha256": ev.label_map_sha256(pred), **ev.score(pred, sdir, v.output_classes, v.task)}
        res = {"variant": v.name, "data": j0["data"], "split": None, "pred_dir": str(pred_dir), "backend": "tt",
               "profile": g.profile,
               "neg_control": "decoder.transpconvs[-1] taps mirrored" if g.neg_control else None,
               "provenance": {"git_commit": commits[0] if len(commits) == 1 else None,
                              "git_dirty": any(m["provenance"]["git_dirty"] for m in metas), "unit_commits": commits},
               "command": "packaging/harvest_e2e.py (units below)", "units": metas,
               "job_ids": [m["job_id"] for m in metas],
               "parts": [{"key": p.key, "url": p.url, "zip_sha256": p.zip_sha256, "folds": p.folds,
                          "checkpoint_sha256": [c.sha256 for c in p.checkpoints]} for p in v.parts],
               "subjects": {g.subject: entry}}
    neg_parts = sorted({jobs[jid]["part"] for jid in g.units.values() if jobs[jid]["neg_control"] and jobs[jid]["part"]})
    res["neg_control_part"] = neg_parts[0] if neg_parts else None
    res["compare_to"] = str((compare_to or _ref_path(g)).relative_to(ROOT))
    entry.update(metrics(pred, ref, g.subject, v.output_classes, entry))
    return res


def _ref_path(g) -> Path:
    return REF_DIR / f"results_{g.variant.replace('/', '_').replace(':', '_')}_{g.subject}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print the state, write nothing")
    a = ap.parse_args()
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    meta = json.loads(META.read_text())["jobs"]
    parts = {v: [p.key for p in reg.variant(v).parts] for v in {j["variant"] for j in meta}}
    jobs = _job_by_id(meta)
    for g in groups(meta, LOGDIR, parts):
        name = result_name(g)
        if (OUT_DIR / name).exists():
            print(f"written  {name}")
            continue
        if not g.ready:
            print(f"{'failed ' if g.failed else 'waiting'}  {name}: missing {len(g.missing)}, failed {g.failed}")
            continue
        ref_path = _ref_path(g)
        if not ref_path.exists():
            print(f"no ref   {name}: run eval_variants.py --backend cpu_fp32 for {ref_path.name}")
            continue
        if a.check:
            print(f"ready    {name}")
            continue
        res = build_result(g, jobs, reg, json.loads(ref_path.read_text()))
        tmp = OUT_DIR / (name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        tmp.replace(OUT_DIR / name)
        s = res["subjects"][g.subject]
        print(f"wrote    {name}: agreement {s['agreement_vs_cpu_fp32']['voxel_label_agreement']:.5f}, "
              f"mean Dice delta {s.get('mean_dice_delta_vs_cpu_fp32')}")


if __name__ == "__main__":
    main()
