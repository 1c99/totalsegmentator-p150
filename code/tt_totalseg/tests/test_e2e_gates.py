"""The end-to-end gates (test_e2e_device.gates.json) against the committed ttsim runs: every frozen run passes, the
broken-network control fails, each profile has its own gates, and the device test cannot run a profile or subject it
has no gate or data for without saying so. Reads committed files only; no device."""
import json
from pathlib import Path

import pytest

from tt_totalseg.tests import test_e2e_device as e2e

ROOT = Path(__file__).resolve().parents[3]
NEG_CONTROL = ROOT / "eval/sim/stage_pcc_tt_fast_full_s0802_negctl.json"


def _gates():
    return {p: e2e.frozen_gates(p) for p in ("accurate", "fast")}


def _committed_value(key: str, source: str) -> float:
    if source.endswith(".nii.gz"):
        import nibabel as nib
        import numpy as np
        got, ref = (np.asanyarray(nib.load(p).dataobj) for p in (ROOT / source, e2e.SAMPLE_REF_SEG))
        return float((got == ref).mean())
    d = json.loads((ROOT / source).read_text())
    if "subjects" in d:
        (s,) = d["subjects"].values()
        if key.endswith("voxel_label_agreement"):
            return s["agreement_vs_cpu_fp32"]["voxel_label_agreement"]
        return abs(s["mean_dice_delta_vs_cpu_fp32"])
    return d["voxel_label_agreement"]


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_every_committed_run_passes_its_frozen_gate(profile):
    for key, g in _gates()[profile].items():
        for src in g["sources"]:
            v = _committed_value(key, src)
            assert e2e.passes(profile, key, v), (profile, key, src, v)
        worst = min if g["direction"] == "min" else max
        assert worst(_committed_value(key, s) for s in g["sources"]) == g["value_at_freeze"], (profile, key)


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_the_broken_network_control_fails_every_voxel_agreement_gate(profile):
    control = json.loads(NEG_CONTROL.read_text())
    assert control["neg_control"] and not control["all_pass"]
    for key in _gates()[profile]:
        if key.endswith("voxel_label_agreement"):
            assert not e2e.passes(profile, key, control["tile_argmax_agreement"]), (profile, key)


def test_fast_gates_are_frozen_from_the_committed_fast_runs():
    fast = _gates()["fast"]
    assert set(fast) == {"sample.voxel_label_agreement", "gate.voxel_label_agreement", "gate.mean_dice_abs_delta"}
    assert sorted(fast["gate.voxel_label_agreement"]["sources"]) == [
        "eval/results_tt_fast_gate_s0235.json", "eval/results_tt_fast_gate_s0802.json"]


def test_a_profile_without_a_frozen_gate_fails_instead_of_borrowing_another():
    with pytest.raises(pytest.fail.Exception, match="no frozen fast gate"):
        e2e.gate("fast", "heldout.voxel_label_agreement")


def test_a_missing_subject_fails_unless_the_run_opts_out(monkeypatch, tmp_path):
    from tt_totalseg import config
    monkeypatch.setattr(config, "EVAL_DATA_DIR", tmp_path)
    monkeypatch.delenv("TT_E2E_ALLOW_MISSING", raising=False)
    with pytest.raises(pytest.fail.Exception, match="s0735"):
        e2e.subject_dir("s0735")
    monkeypatch.setenv("TT_E2E_ALLOW_MISSING", "1")
    with pytest.raises(pytest.skip.Exception, match="s0735"):
        e2e.subject_dir("s0735")


def test_split_subjects_are_separate_test_cases():
    ids = [p.id for p in e2e.SPLIT_CASES]
    assert ids == [f"{split}-{sid}" for split in ("gate", "heldout") for sid in e2e._subjects(split)]


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_smoke_test_uses_the_frozen_sample_gate_of_the_served_profile(profile):
    from tt_totalseg.server.smoke_test import reference_gate
    assert reference_gate(profile) == _gates()[profile]["sample.voxel_label_agreement"]["threshold"]
