"""The variant end-to-end gates (test_e2e_variants.gates.json) against the committed ttsim runs of
code/scripts/eval_variants.py --backend tt: every run either has a frozen gate and passes it or is recorded as a first run
that failed the thresholds (no gate frozen from it), and the device negative control (last transposed conv's taps
mirrored) fails them. Reads committed files only; no device."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
GATES = Path(__file__).with_name("test_e2e_variants.gates.json")
RUNS = sorted((ROOT / "eval" / "sim" / "variants").glob("results_tt_*.json"))


def _gates() -> dict:
    return json.loads(GATES.read_text())


def measured(run: dict) -> dict:
    """(variant:profile:subject) -> {voxel_label_agreement, mean_dice_abs_delta (None without ground truth)}."""
    out = {}
    for sid, s in run["subjects"].items():
        d = s.get("mean_dice_delta_vs_cpu_fp32")
        out[f"{run['variant']}:{run['profile']}:{sid}"] = {
            "voxel_label_agreement": s["agreement_vs_cpu_fp32"]["voxel_label_agreement"],
            "mean_dice_abs_delta": None if d is None else abs(d)}
    return out


def passes(values: dict, thresholds: dict) -> bool:
    ok = values["voxel_label_agreement"] >= thresholds["voxel_label_agreement_min"]
    if values["mean_dice_abs_delta"] is not None:
        ok = ok and values["mean_dice_abs_delta"] <= thresholds["mean_dice_abs_delta_max"]
    return ok


def test_thresholds_are_the_frozen_end_to_end_values():
    assert _gates()["thresholds"] == {"voxel_label_agreement_min": 0.995, "mean_dice_abs_delta_max": 0.005}


def _values(rec: dict) -> dict:
    return {k: rec[k] for k in ("voxel_label_agreement", "mean_dice_abs_delta")}


def problems(run: dict, rel: str, g: dict) -> list:
    """Why a device run in eval/sim/variants is not accepted: an empty run, a gated key measured without the Dice its
    gate was frozen with, a gated key below its gate, a held-out check or re-run whose record differs from what the run
    measures, or an ungated key recorded neither as a failing first run (or a re-run of one) nor as a green run pending
    its family negative control."""
    if not run["subjects"]:
        return [f"{rel}: no subjects"]
    out = []
    for key, v in measured(run).items():
        if key in g["gates"]:
            if g["gates"][key]["mean_dice_abs_delta"] is not None and v["mean_dice_abs_delta"] is None:
                out.append(f"{key}: no Dice delta, but its gate was frozen with one")
            elif not passes(v, g["thresholds"]):
                out.append(f"{key}: fails its gate {v}")
        elif key in g.get("pending_negative_control", {}):
            if g["pending_negative_control"][key]["source"] != rel:
                out.append(f"{key}: pending from another run; {rel} is not recorded")
            elif not passes(v, g["thresholds"]):
                out.append(f"{key}: pending as green but fails {v}")
        elif key in g.get("held_out_checks", {}):
            rec = g["held_out_checks"][key]
            if rec["source"] != rel:
                out.append(f"{key}: held-out check from another run; {rel} is not recorded")
            elif _values(rec) != v or rec["passes"] != passes(v, g["thresholds"]):
                out.append(f"{key}: held-out check recorded {rec}, measures {v}")
        elif key in g["failed_first_runs"] and rel in {r["source"] for r in g["failed_first_runs"][key].get("reruns", [])}:
            rec = next(r for r in g["failed_first_runs"][key]["reruns"] if r["source"] == rel)
            if _values(rec) != v:
                out.append(f"{key}: re-run recorded {_values(rec)}, measures {v}")
        elif g["failed_first_runs"].get(key, {}).get("source") != rel:
            out.append(f"{key}: no gate (packaging/freeze_variant_gates.py)")
        elif passes(v, g["thresholds"]):
            out.append(f"{key} passes now; it is recorded as failing")
    return out


def negctl_problems(run: dict, rel: str, g: dict) -> list:
    """Why a committed negative control is not accepted: it is empty, or it passes the thresholds and is not recorded
    under passing_negative_controls with exactly the values it measures."""
    if not run["subjects"]:
        return [f"{rel}: no subjects"]
    if not any(passes(v, g["thresholds"]) for v in measured(run).values()):
        return []
    rec = g.get("passing_negative_controls", {}).get(rel)
    if rec is None:
        return [f"{rel}: a mirrored-taps network passed the variant gates and is not recorded as passing"]
    return [] if rec["measured"] == measured(run) else [f"{rel}: recorded {rec['measured']}, measures {measured(run)}"]


@pytest.mark.parametrize("path", [p for p in RUNS if not p.stem.endswith("_negctl")], ids=lambda p: p.stem)
def test_every_device_run_passes_its_frozen_gate_or_is_recorded_as_failing(path):
    assert problems(json.loads(path.read_text()), path.relative_to(ROOT).as_posix(), _gates()) == []


def _gated_s0802_run(**subject) -> dict:
    s = {"agreement_vs_cpu_fp32": {"voxel_label_agreement": 0.999}, **subject}
    return {"variant": "total/fastest", "profile": "fast", "subjects": {"s0802": s}}


def test_a_run_with_no_subjects_is_not_accepted():
    assert problems({"variant": "total/fastest", "profile": "fast", "subjects": {}}, "x.json", _gates())


def test_a_gated_run_without_its_dice_delta_is_not_accepted():
    g = _gates()
    assert g["gates"]["total/fastest:fast:s0802"]["mean_dice_abs_delta"] is not None
    assert problems(_gated_s0802_run(), "x.json", g)
    assert problems(_gated_s0802_run(mean_dice_delta_vs_cpu_fp32=0.001), "x.json", g) == []


def test_every_committed_negative_control_fails_the_gates_or_is_recorded_as_passing():
    negs = [p for p in RUNS if p.stem.endswith("_negctl")]
    assert negs and set(_gates()["negative_controls"]) == {p.relative_to(ROOT).as_posix() for p in negs}
    for p in negs:
        assert negctl_problems(json.loads(p.read_text()), p.relative_to(ROOT).as_posix(), _gates()) == []


def test_a_passing_negative_control_is_accepted_only_when_recorded_with_its_values():
    run = _gated_s0802_run()
    g = {**_gates(), "passing_negative_controls": {}}
    assert negctl_problems(run, "n_negctl.json", g)
    g["passing_negative_controls"]["n_negctl.json"] = {"families": ["F3"], "measured": measured(run)}
    assert negctl_problems(run, "n_negctl.json", g) == []
    g["passing_negative_controls"]["n_negctl.json"]["measured"] = {"total/fastest:fast:s0802": {
        "voxel_label_agreement": 0.998, "mean_dice_abs_delta": None}}
    assert negctl_problems(run, "n_negctl.json", g)


def test_a_held_out_run_is_accepted_only_as_its_recorded_check():
    run = {"variant": "total_mr/fast", "profile": "accurate", "subjects": {"s0293": {
        "split": "held_out", "agreement_vs_cpu_fp32": {"voxel_label_agreement": 0.999}, "mean_dice_delta_vs_cpu_fp32": 0.0}}}
    g = {**_gates(), "held_out_checks": {}}
    assert problems(run, "h.json", g)
    g["held_out_checks"]["total_mr/fast:accurate:s0293"] = {"voxel_label_agreement": 0.999, "mean_dice_abs_delta": 0.0,
                                                            "passes": True, "source": "h.json"}
    assert problems(run, "h.json", g) == []
    assert problems(run, "other.json", g)


@pytest.mark.parametrize("section", ["gates", "failed_first_runs"])
def test_every_recorded_value_is_what_its_committed_source_measures(section):
    """ttsim is deterministic, so a frozen value that no longer matches its source means the run or the gate changed."""
    for key, rec in _gates()[section].items():
        src = ROOT / rec["source"]
        assert src.is_file(), f"{key}: source {rec['source']} is gone"
        got = measured(json.loads(src.read_text()))[key]
        for metric in ("voxel_label_agreement", "mean_dice_abs_delta"):
            assert got[metric] == rec[metric], (key, metric, got[metric], rec[metric])


@pytest.mark.parametrize("section", ["gates", "failed_first_runs"])
def test_a_record_from_a_dirty_tree_carries_a_note(section):
    """A source run with git_dirty true needs a dirty_tree_note; the test checks it exists, not what it says."""
    for key, rec in _gates()[section].items():
        if json.loads((ROOT / rec["source"]).read_text())["provenance"]["git_dirty"]:
            assert rec.get("dirty_tree_note"), f"{key}: source ran on a dirty tree and the record does not explain it"


def _run_from(rel: str, **override) -> dict:
    run = json.loads((ROOT / rel).read_text())
    for s in run["subjects"].values():
        s["agreement_vs_cpu_fp32"] = {**s["agreement_vs_cpu_fp32"], **override}
    return run


def test_a_held_out_check_whose_run_measures_other_values_is_not_accepted():
    g = _gates()
    key, rec = next(iter(g["held_out_checks"].items()))
    assert problems(_run_from(rec["source"]), rec["source"], g) == []
    assert problems(_run_from(rec["source"], voxel_label_agreement=0.99), rec["source"], g)
    g["held_out_checks"][key] = {**rec, "passes": not rec["passes"]}
    assert problems(_run_from(rec["source"]), rec["source"], g)


def test_a_rerun_whose_run_measures_other_values_than_its_record_is_not_accepted():
    g = _gates()
    rec = g["failed_first_runs"]["total_v3/fastest:fast:s0802"]["reruns"][0]
    assert problems(_run_from(rec["source"]), rec["source"], g) == []
    assert problems(_run_from(rec["source"], voxel_label_agreement=0.996), rec["source"], g)
