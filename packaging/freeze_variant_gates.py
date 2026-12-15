#!/usr/bin/env python3
"""Freeze code/tt_totalseg/tests/test_e2e_variants.gates.json from the committed ttsim variant runs
(eval/sim/variants/results_tt_*.json). Thresholds are the frozen end-to-end values of test_e2e_device.gates.json
(0.995 agreement, 0.005 mean-Dice delta) and are never changed; an existing gate is never changed.

A run key (variant:profile:subject) seen for the first time:
- fails the thresholds: recorded under failed_first_runs, no gate. A later run of a failed key (a `_rerun1` file) is
  appended to that record's `reruns` and never becomes a gate.
- passes, and every model family of the variant's parts has a committed negative control (`*_negctl.json`) that fails
  the thresholds: frozen as a gate with its value.
- passes, but a family has no failing negative control yet: recorded under pending_negative_control with its
  first-green value; frozen with that value (first_green_at kept) once the control lands.
A negative control's families are those of its mirrored part (`neg_control_part`), or of the whole variant. A control
that passes the thresholds is recorded under passing_negative_controls with its values and families: the thresholds
cannot tell that broken network from a correct one, so it controls nothing.
A run on a held-out subject (split "held_out" in eval_splits.json or eval_splits_mr.json) is recorded under
held_out_checks with its value and pass/fail, and is never a gate. Every other split can freeze a gate: "gate" subjects,
and "sample" for the specialist samples (mr_tof, mr_spine), which have no ground truth and so gate on voxel agreement
only (mean-Dice delta null).
Gates frozen before the family rule (2026-11-03) stay as they are.

    python3 packaging/freeze_variant_gates.py
"""
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tt_totalseg.tests.test_e2e_variants_gates import GATES, RUNS, measured, passes  # noqa: E402

THRESHOLDS = {"voxel_label_agreement_min": 0.995, "mean_dice_abs_delta_max": 0.005}
NOTE = ("Variant end-to-end gates: the fp32 CPU map of the same variant and subject (eval/variants/results_*_<subject>.json, "
        "label map sha256-checked) against the TT map from eval_variants.py --backend tt on ttsim. Thresholds are the "
        "frozen end-to-end values of test_e2e_device.gates.json. Each gate is frozen at its run's first green result; never "
        "loosen. N = 1 subject per gate.")


def _families_of(run: dict, fam: dict) -> set:
    return set(fam.get(run.get("neg_control_part")) or fam[run["variant"]])


def freeze(g: dict, runs: list, fam: dict, now: str) -> dict:
    """g: the gates file; runs: [(repo-relative path, run)]; fam: variant or part key -> {family}."""
    assert g["thresholds"] == THRESHOLDS, "thresholds changed; frozen gates are never loosened"
    g.setdefault("pending_negative_control", {})
    g.setdefault("passing_negative_controls", {})
    g.setdefault("held_out_checks", {})
    controlled = set()
    for rel, run in runs:
        if Path(rel).stem.endswith("_negctl"):
            if rel not in g["negative_controls"]:
                g["negative_controls"].append(rel)
            if not run["subjects"]:
                continue
            if any(passes(v, THRESHOLDS) for v in measured(run).values()):
                if rel not in g["passing_negative_controls"]:
                    g["passing_negative_controls"][rel] = {"families": sorted(_families_of(run, fam)),
                                                           "measured": measured(run), "recorded_at": now}
                    print(f"NEGATIVE CONTROL PASSES {rel}: {measured(run)}; controls nothing")
            else:
                controlled |= _families_of(run, fam)
    for rel, run in runs:
        if Path(rel).stem.endswith("_negctl"):
            continue
        commit = run["provenance"]["git_commit"]
        for (key, v), sid in zip(measured(run).items(), run["subjects"]):
            if key in g["gates"]:
                continue
            if run["subjects"][sid].get("split") == "held_out":
                if key not in g["held_out_checks"]:
                    g["held_out_checks"][key] = {**v, "passes": passes(v, THRESHOLDS), "recorded_at": now,
                                                 "source": rel, "commit": commit}
                    print(f"HELD-OUT CHECK {key}: {v} ({rel}); not a gate")
                continue
            if key in g["failed_first_runs"]:
                rec = g["failed_first_runs"][key]
                if rel != rec["source"] and rel not in {r["source"] for r in rec.get("reruns", [])}:
                    rec.setdefault("reruns", []).append({**v, "recorded_at": now, "source": rel, "commit": commit})
                    print(f"RERUN of failed {key}: {v} ({rel}); not a gate")
                continue
            pend = g["pending_negative_control"].get(key)
            if pend is None:
                if not passes(v, THRESHOLDS):
                    g["failed_first_runs"][key] = {**v, "recorded_at": now, "source": rel, "commit": commit}
                    print(f"NOT FROZEN {key}: {v} fails {THRESHOLDS} ({rel})")
                    continue
                pend = {**v, "recorded_at": now, "source": rel, "commit": commit}
            missing = sorted(_families_of(run, fam) - controlled)
            if missing:
                g["pending_negative_control"][key] = {**pend, "missing_families": missing}
                print(f"PENDING {key}: green, no failing negative control for {missing}")
                continue
            g["pending_negative_control"].pop(key, None)
            g["gates"][key] = {k: pend[k] for k in ("voxel_label_agreement", "mean_dice_abs_delta")}
            g["gates"][key].update(frozen_at=now, first_green_at=pend["recorded_at"], source=pend["source"],
                                   commit=pend["commit"])
            print(f"frozen {key}: {g['gates'][key]}")
    return g


def families() -> dict:
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    by_model = {m["model"]: f["family"] for f in json.loads((ROOT / "eval" / "arch_families.json").read_text()) for m in f["models"]}
    fam = {k: {f} for k, f in by_model.items()}
    fam.update({n: {by_model[p.key] for p in reg.variant(n).parts} for n in reg.variants})
    return fam


def main():
    g = json.loads(GATES.read_text()) if GATES.exists() else {"note": NOTE, "thresholds": THRESHOLDS, "gates": {},
                                                               "negative_controls": [], "failed_first_runs": {}}
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    runs = [(p.relative_to(ROOT).as_posix(), json.loads(p.read_text())) for p in RUNS]
    GATES.write_text(json.dumps(freeze(g, runs, families(), now), indent=1) + "\n")


if __name__ == "__main__":
    main()
