"""code/scripts/eval.py records what it compared: each label map's sha256 and the code's git commit, and refuses to
compare against a reference label map that is not the one its results file recorded. No device, no CT."""
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[2] / "scripts" / "eval.py"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("ts_eval_script", EVAL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def ref_run(tmp_path, ev):
    arr = np.zeros((4, 4, 4), np.uint8)
    arr[1, 1, 1] = 3
    nib.save(nib.Nifti1Image(arr, np.eye(4)), tmp_path / "s1.nii.gz")
    return arr, {"backend": "cpu_fp32", "pred_dir": str(tmp_path),
                 "subjects": {"s1": {"label_map_sha256": ev.label_map_sha256(arr)}}}


def test_reference_label_map_matches_its_recorded_sha(ev, ref_run):
    arr, other = ref_run
    got, info = ev.reference_pred(other, "s1")
    assert (got == arr).all() and info == {"sha256": ev.label_map_sha256(arr), "verified": True}


def test_a_replaced_reference_label_map_is_refused(ev, ref_run):
    _, other = ref_run
    other["subjects"]["s1"]["label_map_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="sha256"):
        ev.reference_pred(other, "s1")


def test_a_reference_run_without_a_recorded_sha_is_marked_unverified(ev, ref_run):
    arr, other = ref_run
    del other["subjects"]["s1"]["label_map_sha256"]
    _, info = ev.reference_pred(other, "s1")
    assert info == {"sha256": ev.label_map_sha256(arr), "verified": False}


def test_provenance_names_the_code_commit(ev):
    p = ev.provenance()
    if p["git_commit"] is None:
        pytest.skip("not a git checkout (a git archive); test_provenance_outside_a_checkout covers it")
    assert len(p["git_commit"]) == 40 and isinstance(p["git_dirty"], bool)


def test_provenance_outside_a_checkout_says_unknown_not_clean(ev, tmp_path):
    p = ev.provenance(tmp_path)
    assert p == {"git_commit": None, "git_dirty": None}


def test_provenance_without_git_installed_says_unknown(ev, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert ev.provenance() == {"git_commit": None, "git_dirty": None}


def test_a_reference_map_recorded_on_another_machine_is_read_from_this_checkout(ev, tmp_path, monkeypatch):
    """Results files record an absolute pred_dir (the Mac checkout, or a worktree); in a different checkout the same
    eval/preds/... path under this checkout is the map, still sha256-checked."""
    arr = np.zeros((4, 4, 4), np.uint8)
    arr[2, 1, 0] = 5
    here = tmp_path / "eval" / "preds" / "variants" / "total_fast"
    here.mkdir(parents=True)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), here / "s1.nii.gz")
    monkeypatch.setattr(ev, "PORT_ROOT", tmp_path)
    other = {"backend": "cpu_fp32", "pred_dir": "/mnt/other-machine/ports/totalsegmentator-p150.wt-variants/eval/preds/variants/total_fast",
             "subjects": {"s1": {"label_map_sha256": ev.label_map_sha256(arr)}}}
    got, info = ev.reference_pred(other, "s1")
    assert (got == arr).all() and info["verified"]


def test_agreement_of_two_maps_without_any_foreground_class(ev):
    """Found on the p150: brain_aneurysm on its specialist sample predicts no aneurysm in fp32 or on the device; the
    comparison is all background, which is a result (agreement 1), not a crash."""
    a = np.zeros((3, 3, 3), np.uint8)
    r = ev.agreement(a, a.copy(), {"brain_aneurysm": 1})
    assert r["voxel_label_agreement"] == 1.0 and r["dice_vs_other_per_class"] == {}
    assert r["mean_dice_vs_other"] is None and r["min_dice_vs_other"] is None and r["worst_classes"] == []
