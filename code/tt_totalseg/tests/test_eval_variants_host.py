"""code/scripts/eval_variants.py with the tt backend: the CLI, the comparison with an fp32 CPU run (label maps checked by
sha256), the result file name and the negative control. No device, no CT."""
import argparse
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_variants.py"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("ts_eval_variants_script", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cli_takes_the_tt_backend_a_profile_and_a_reference(ev, tmp_path):
    a = ev.parse_args(["--variant", "total/fastest", "--backend", "tt", "--profile", "fast", "--subjects", "s0802",
                       "--compare-to", str(tmp_path / "ref.json"), "--neg-control",
                       "--out", str(tmp_path / "negctl.json")])
    assert (a.backend, a.profile, a.neg_control, a.compare_to) == ("tt", "fast", True, tmp_path / "ref.json")
    with pytest.raises(SystemExit):
        ev.parse_args(["--variant", "total/fastest", "--backend", "tt"])          # tt needs a profile


def test_comparison_reports_agreement_and_dice_against_the_recorded_map(ev, tmp_path):
    ref = np.zeros((6, 6, 6), np.uint8)
    ref[1:4, 1:4, 1:4] = 2
    nib.save(nib.Nifti1Image(ref, np.eye(4)), tmp_path / "s1.nii.gz")
    other = {"backend": "cpu_fp32", "pred_dir": str(tmp_path),
             "subjects": {"s1": {"label_map_sha256": ev.label_map_sha256(ref), "mean_dice_present": 0.5}}}
    pred = ref.copy()
    pred[1, 1, 1] = 0
    out = ev.compare(pred, other, "s1", {2: "liver"}, mean_dice=0.49)
    a = out["agreement_vs_cpu_fp32"]
    assert a["voxel_label_agreement"] == pytest.approx(1 - 1 / 216)
    assert a["dice_vs_other_per_class"]["liver"] == pytest.approx(2 * 26 / 53)
    assert a["reference_label_map"] == {"sha256": ev.label_map_sha256(ref), "verified": True}
    assert out["mean_dice_delta_vs_cpu_fp32"] == pytest.approx(-0.01)
    other["subjects"]["s1"]["label_map_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="sha256"):
        ev.compare(pred, other, "s1", {2: "liver"}, mean_dice=None)


def test_device_results_are_named_by_backend_profile_subjects_and_control(ev):
    ns = lambda **k: argparse.Namespace(**{"backend": "cpu_fp32", "profile": None, "neg_control": False,  # noqa: E731
                                           "split": "all", "subjects": None, **k})
    assert ev.results_path(ns(), "total_fastest").name == "results_total_fastest.json"
    p = ev.results_path(ns(backend="tt", profile="fast", subjects=["s0802"]), "total_fastest")
    assert p.relative_to(ev.config.PORT_ROOT).as_posix() == "eval/sim/variants/results_tt_fast_total_fastest_s0802.json"
    p = ev.results_path(ns(backend="tt", profile="fast", subjects=["s0802"], neg_control=True), "total_fastest")
    assert p.name == "results_tt_fast_total_fastest_s0802_negctl.json"


def test_negative_control_mirrors_only_the_last_upsample(ev):
    from tt_totalseg.tests.test_arch import registry_block
    from tt_totalseg._vendor.tt_med_common.unet.arch import build_torch
    from tt_totalseg.variants.registry import load_registry
    part = load_registry().models["298:nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"]
    torch.manual_seed(0)
    net = build_torch(registry_block({"network_class_name": part.network_class_name, "arch_kwargs": part.arch_kwargs,
                                      "_kw_requires_import": list(part.arch_kwargs_req_import)}), 1, 3)
    sd = net.state_dict()
    bad = ev.mirror_last_upsample(net).state_dict()
    last = f"decoder.transpconvs.{len(net.decoder.transpconvs) - 1}.weight"
    assert [k for k in sd if not torch.equal(sd[k], bad[k])] == [last]
    assert torch.equal(bad[last], sd[last].flip(2, 3, 4))


def test_a_variant_without_matching_ground_truth_scores_no_mean(ev, tmp_path):
    """body_mr predicts body_trunc / body_extremities; the MR ground truth has neither, so there is no mean Dice."""
    (tmp_path / "segmentations").mkdir()
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.uint8), np.eye(4)), tmp_path / "segmentations" / "liver.nii.gz")
    s = ev.score(np.ones((4, 4, 4), np.uint8), tmp_path, {1: "body_trunc", 2: "body_extremities"}, "body_mr")
    assert s["mean_dice_present"] is None and s["n_present"] == 0 and s["gt_not_predicted"] == ["liver"]


def test_a_device_rerun_never_overwrites_a_committed_result(ev, tmp_path):
    # results_tt_fast_total_fastest_s0802.json is the ttsim run its frozen variant gate was copied from
    argv = ["--variant", "total/fastest", "--backend", "tt", "--profile", "fast", "--subjects", "s0802"]
    assert ev.results_path(ev.argparse.Namespace(backend="tt", profile="fast", neg_control=False, split="all",
                                                 subjects=["s0802"], out=None), "total_fastest").is_file()
    with pytest.raises(SystemExit):
        ev.parse_args(argv)
    a = ev.parse_args(argv + ["--out", str(tmp_path / "p150.json")])
    assert ev.results_path(a, "total_fastest") == tmp_path / "p150.json"


def test_a_device_run_never_overwrites_an_existing_out(ev, tmp_path):
    kept = tmp_path / "p150.json"
    kept.write_text("{}")
    with pytest.raises(SystemExit):
        ev.parse_args(["--variant", "total/fastest", "--backend", "tt", "--profile", "fast", "--subjects", "s0802",
                       "--out", str(kept)])


def test_device_label_maps_are_named_by_their_results_file(ev, tmp_path):
    # a --split all rerun must not write into the directory the committed s0802 result's label_map_sha256 describes
    tt = ["--variant", "total/fastest", "--backend", "tt", "--profile", "fast"]
    every = ev.pred_dir_for(ev.parse_args(tt + ["--split", "all"]), "total_fastest")
    assert every.name == "results_tt_fast_total_fastest_all"
    assert every != ev.pred_dir_for(ev.parse_args(tt + ["--out", str(tmp_path / "p150.json")]), "total_fastest")


def _stub_device_run(ev, monkeypatch, out, crash_at=None):
    """main() on a stand-in variant: no device, no CT; segment_variant returns a 2x2x2 map."""
    import types
    part = types.SimpleNamespace(key="p", url="u", zip_sha256="z", folds=[0], checkpoints=[], is_v1=False)
    v = types.SimpleNamespace(name="total/fastest", modality="CT", parts=[part], output_classes={1: "liver"},
                              task="total", resample_mm_xyz=[3, 3, 3], step_size=0.5, raw={"input_resampling_order": 3})
    monkeypatch.setattr(ev, "load_registry", lambda: types.SimpleNamespace(variant=lambda name: v))
    monkeypatch.setattr(ev, "tt_forward_factory", lambda *a: (lambda p: None))
    monkeypatch.setattr(ev, "load_part", lambda *a: None)
    monkeypatch.setattr(ev, "provenance", lambda: {})
    monkeypatch.setattr(ev, "set_deterministic", lambda n: None)
    img = nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4))
    monkeypatch.setattr(ev, "load_image", lambda *a: (img, None))
    seg = nib.Nifti1Image(np.ones((2, 2, 2), np.uint8), np.eye(4))
    monkeypatch.setattr(ev, "segment_variant", lambda *a: types.SimpleNamespace(
        seg=seg, network_input_shapes={}, timings_s={}))
    if crash_at == "rename":
        def killed(*a):
            raise KeyboardInterrupt("killed before the results file was renamed into place")
        monkeypatch.setattr(ev.os, "replace", killed)
    monkeypatch.setattr(ev.sys, "argv", ["eval_variants.py", "--variant", "total/fastest", "--backend", "tt",
                                         "--profile", "fast", "--sample", "mr_spine", "--out", str(out)])
    ev.main()


def test_a_device_run_restarted_over_a_partial_label_map_directory_starts_clean(ev, tmp_path, monkeypatch):
    # a whole-variant queue job killed mid-run (VM reboot, OOM) leaves <out>_preds but no <out>; the runner and
    # RETRY_FAILED=1 re-launch the same command, which must discard the partial maps and run again
    out = tmp_path / "x.json"
    stale = tmp_path / "x_preds"
    stale.mkdir()
    (stale / "s_old.nii.gz").write_bytes(b"partial")
    _stub_device_run(ev, monkeypatch, out)
    assert out.is_file()
    assert sorted(p.name for p in stale.iterdir()) == ["mr_spine.nii.gz"]


def test_a_device_run_next_to_its_results_file_still_refuses(ev, tmp_path):
    (tmp_path / "p150_preds").mkdir()
    (tmp_path / "p150.json").write_text("{}")
    with pytest.raises(SystemExit):
        ev.parse_args(["--variant", "total/fastest", "--backend", "tt", "--profile", "fast", "--subjects", "s0802",
                       "--out", str(tmp_path / "p150.json")])


def test_a_device_run_killed_while_writing_its_results_leaves_none(ev, tmp_path, monkeypatch):
    # a truncated results file would make every re-launch of the job refuse its --out
    out = tmp_path / "x.json"
    with pytest.raises(KeyboardInterrupt):
        _stub_device_run(ev, monkeypatch, out, crash_at="rename")
    assert not out.exists()


def test_a_relative_out_records_an_absolute_label_map_dir(ev, tmp_path, monkeypatch):
    """Found on the p150 queue: jobs run from code/ with --out ../eval/preds/...; the harvest, run from the repo root,
    could not find maps recorded relative to code/."""
    monkeypatch.chdir(tmp_path)
    a = ev.parse_args(["--variant", "total/fastest", "--backend", "tt", "--profile", "fast", "--subjects", "s0802",
                       "--out", "raw/x.json"])
    d = ev.pred_dir_for(a, "total_fastest")
    assert d.is_absolute() and d == tmp_path / "raw" / "x_preds"
