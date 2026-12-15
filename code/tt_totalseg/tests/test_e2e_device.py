"""End to end on the tt backend through the production path (`TotalSegmentator.from_pretrained` + `__call__`),
compared with fp32 CPU outputs of the same inputs. Gates: test_e2e_device.gates.json, one set per profile, frozen from
committed ttsim runs by packaging/freeze_e2e_gates.py and never loosened. A profile with no frozen gate fails.

  sample.*   the shipped sample vs its stored fp32 CPU reference label map
  gate.*     gate-split CTs (TotalSegmentator v2.0.1 test split, eval_splits.json), the split that chose the profile
  heldout.*  held-out CTs, never used to choose the device precision

A whole CT costs about one simulator hour per 112x112x128 tile, so the subjects are selected by environment, one test
case per subject; a subject whose CT is missing fails unless TT_E2E_ALLOW_MISSING=1:
  TT_E2E_GATE=s0802  TT_E2E_HELDOUT=s0829  TT_E2E_PROFILE=accurate   (CTs from $TT_TOTALSEG_DATA/eval_cts)
Run as a script for one report without pytest:
  python -m tt_totalseg.tests.test_e2e_device --split heldout --subject s0829 --profile accurate
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.device

HERE = Path(__file__).resolve().parent
GATES_PATH = Path(__file__).with_suffix(".gates.json")
SAMPLES = HERE.parent / "samples"
SAMPLE = SAMPLES / "totalseg_s0802_ct_3mm.nii.gz"
SAMPLE_REF_SEG = SAMPLES / "totalseg_s0802_ct_3mm.reference.seg.nii.gz"
# |mean Dice delta| <= 0.005 vs fp32 CPU is the task-metric gate the port plan fixed before any device run. Voxel label
# agreement started at 0.98 (the tile argmax gate of test_pcc_device.gates.json) and was tightened to 0.995 on
# 2026-10-27: every committed run is >= 0.99796, and the committed broken-network control (dec3 transposed-conv taps
# mirrored, eval/sim/stage_pcc_tt_fast_full_s0802_negctl.json) agrees on 0.98868, which 0.98 let through.
THRESHOLDS = {
    "voxel_label_agreement": {"threshold": 0.995, "direction": "min", "metric": "voxel_label_agreement"},
    "mean_dice_abs_delta": {"threshold": 0.005, "direction": "max", "metric": "abs(mean Dice tt - mean Dice fp32)"},
}


def gate_key(profile: str, key: str) -> str:
    """Gates of the default profile keep the plain '<split>.<metric>' key; other profiles prefix '<profile>:'."""
    from tt_totalseg.tt.profiles import DEFAULT_PROFILE
    return key if profile == DEFAULT_PROFILE else f"{profile}:{key}"


def frozen_gates(profile: str) -> dict:
    """'<split>.<metric>' -> gate entry, for one profile."""
    rows = json.loads(GATES_PATH.read_text())["gates"]
    return {k.split(":", 1)[-1]: v for k, v in rows.items() if v["profile"] == profile}


def gate(profile: str, key: str) -> dict:
    g = frozen_gates(profile).get(key)
    if g is None:
        pytest.fail(f"no frozen {profile} gate {key} in {GATES_PATH.name}; freeze one from a committed run "
                    "(packaging/freeze_e2e_gates.py) before gating this profile")
    return g


def passes(profile: str, key: str, value: float) -> bool:
    """NaN fails both directions."""
    g = gate(profile, key)
    return bool(value >= g["threshold"]) if g["direction"] == "min" else bool(value <= g["threshold"])


def mean_dice(pred: np.ndarray, subject_dir: Path, classes: dict) -> float:
    import nibabel as nib
    scores = []
    for idx, name in classes.items():
        gt = np.asanyarray(nib.load(subject_dir / "segmentations" / f"{name}.nii.gz").dataobj) > 0
        n_gt = int(gt.sum())
        if n_gt:
            p = pred == idx
            scores.append(2 * int(np.logical_and(gt, p).sum()) / (n_gt + int(p.sum())))
    return float(np.mean(scores))


def run_subject(tt_model, cpu_model, ct: Path, subject_dir: Path = None) -> dict:
    tt_out, cpu_out = tt_model(ct), cpu_model(ct)
    r = {"input": ct.name, "voxel_label_agreement": float((tt_out.labels == cpu_out.labels).mean()),
         "network_input_shapes": tt_out.network_input_shapes, "profile": tt_out.profile}
    if subject_dir is not None and (subject_dir / "segmentations").is_dir():
        d_tt, d_cpu = (mean_dice(o.labels, subject_dir, tt_out.class_names) for o in (tt_out, cpu_out))
        r.update({"mean_dice_tt": d_tt, "mean_dice_fp32": d_cpu, "mean_dice_abs_delta": abs(d_tt - d_cpu)})
    return r


def _subjects(split):
    env = {"gate": "TT_E2E_GATE", "heldout": "TT_E2E_HELDOUT"}[split]
    return [s for s in os.environ.get(env, {"gate": "s0802", "heldout": "s0829"}[split]).split(",") if s]


def subject_dir(sid: str) -> Path:
    from tt_totalseg import config
    sdir = config.EVAL_DATA_DIR / sid
    if not (sdir / "ct.nii.gz").is_file():
        msg = f"{sid}: {sdir / 'ct.nii.gz'} not on disk (code/scripts/fetch_eval_data.py)"
        if os.environ.get("TT_E2E_ALLOW_MISSING") == "1":
            pytest.skip(msg)
        pytest.fail(msg + "; set TT_E2E_ALLOW_MISSING=1 to skip it")
    return sdir


SPLIT_CASES = [pytest.param(split, sid, id=f"{split}-{sid}") for split in ("gate", "heldout") for sid in _subjects(split)]


@pytest.fixture(scope="module")
def models():
    pytest.importorskip("ttnn")
    from tt_totalseg.api import TotalSegmentator
    profile = os.environ.get("TT_E2E_PROFILE") or None
    tt_model = TotalSegmentator.from_pretrained(backend="tt", profile=profile, warmup=False)
    cpu_model = TotalSegmentator.from_pretrained(backend="cpu_fp32", warmup=False)
    yield tt_model, cpu_model
    tt_model.close()


def test_sample(models):
    import nibabel as nib
    tt_model, _ = models
    out = tt_model(SAMPLE)
    ref = np.asanyarray(nib.load(SAMPLE_REF_SEG).dataobj)
    agree = float((out.labels == ref).mean())
    assert passes(tt_model.profile, "sample.voxel_label_agreement", agree), (tt_model.profile, agree)


@pytest.mark.parametrize("split,sid", SPLIT_CASES)
def test_split(models, split, sid):
    tt_model = models[0]
    for metric in ("voxel_label_agreement", "mean_dice_abs_delta"):
        gate(tt_model.profile, f"{split}.{metric}")
    sdir = subject_dir(sid)
    r = run_subject(*models, sdir / "ct.nii.gz", sdir)
    for metric in ("voxel_label_agreement", "mean_dice_abs_delta"):
        assert passes(tt_model.profile, f"{split}.{metric}", r[metric]), (tt_model.profile, sid, metric, r[metric])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["sample", "gate", "heldout"], required=True)
    ap.add_argument("--subject")
    ap.add_argument("--profile", choices=["fast", "accurate"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from tt_totalseg import config
    from tt_totalseg.api import TotalSegmentator
    tt_model = TotalSegmentator.from_pretrained(backend="tt", profile=a.profile, warmup=False)
    cpu_model = TotalSegmentator.from_pretrained(backend="cpu_fp32", warmup=False)
    if a.split == "sample":
        r = run_subject(tt_model, cpu_model, SAMPLE)
    else:
        sdir = config.EVAL_DATA_DIR / a.subject
        r = run_subject(tt_model, cpu_model, sdir / "ct.nii.gz", sdir)
    frozen = frozen_gates(tt_model.profile)
    r.update({"split": a.split, "subject": a.subject,
              "pass": {m: passes(tt_model.profile, f"{a.split}.{m}", r[m]) for m in THRESHOLDS
                       if m in r and f"{a.split}.{m}" in frozen}})
    a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    tt_model.close()


if __name__ == "__main__":
    main()
