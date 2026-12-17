"""Gate checks for device tests and freeze scripts, and the never-loosen rule for frozen gates.

Every check is written as a pass test that needs finite numbers: a comparison with NaN is False, so a gate written as
a failure test (`v < threshold`) would pass NaN. A gate is {"threshold", "direction"} with direction "min" or "max";
stage gates are {"pcc" (min), "nrmse" (max)}; task gates are minimums.
"""

from __future__ import annotations

import json
import math
import numbers
import subprocess
from pathlib import Path


def passes(value: float, threshold: float, direction: str) -> bool:
    """`value` meets a `direction` ("min" or "max") gate at `threshold`; never true for a non-finite number."""
    if not (math.isfinite(value) and math.isfinite(threshold)):
        return False
    return value >= threshold if direction == "min" else value <= threshold


def e2e_failures(gates: dict, split: str, metrics: dict) -> list[str]:
    """Failed gates of a `test_e2e_device.gates.json` "gates" dict for one split's metrics. A gate whose metric is
    missing fails, and so does a split with no gate, so a renamed metric or split cannot pass by applying nothing."""
    out = []
    ran = 0
    for key, g in gates.items():
        prefix, _, metric = key.partition(".")
        if prefix != split:
            continue
        ran += 1
        if metric not in metrics:
            out.append(f"{key}: metric {metric!r} missing")
            continue
        v = metrics[metric]
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            out.append(f"{key}: metric {metric!r} = {v!r} is not a number")
            continue
        if not passes(v, g["threshold"], g["direction"]):
            out.append(f"{key} = {v:.6g} vs {g['direction']} {g['threshold']}")
    if not ran:
        out.append(f"split {split!r}: no gate")
    return out


def e2e_verdict(doc: dict, split: str, metrics: dict) -> tuple[str, list[str]]:
    """PASS, XFAIL or FAIL for one split of `test_e2e_device.gates.json`. A miss of a frozen gate ("gates") is FAIL.
    A target that has never had a green run ("targets_not_met") is enforced at its "regression_floor", set just below
    the first p150 value: a missing or non-finite metric, a target with no floor, or a value under the floor is FAIL.
    A value between the floor and the target alone is XFAIL, the state the pcc gates give an unfrozen profile."""
    fail = e2e_failures(doc["gates"], split, metrics)
    targets = {k: v for k, v in doc.get("targets_not_met", {}).items() if k.startswith(split + ".")}
    floors = {k: t["regression_floor"] for k, t in targets.items() if "regression_floor" in t}
    fail += [f"{k}: no regression_floor" for k in targets if k not in floors]
    fail += [f"{m} (regression_floor)" for m in e2e_failures(floors, split, metrics)] if floors else []
    if fail:
        return "FAIL", fail
    missed = e2e_failures(targets, split, metrics) if targets else []
    return ("XFAIL", missed) if missed else ("PASS", [])


def worst(values, direction: str) -> float:
    """The value of `values` closest to failing a gate of `direction`; NaN when any value is NaN."""
    values = [float(v) for v in values]
    if any(math.isnan(v) for v in values):
        return math.nan
    return (min if direction == "min" else max)(values)


def freeze_value(values, threshold: float, direction: str) -> float:
    """The value a gate freezes at (the worst of `values`); refuses when that value fails the threshold."""
    w = worst(values, direction)
    if not passes(w, threshold, direction):
        raise ValueError(f"not frozen: worst value {w} fails {direction} {threshold}")
    return w


def loosened(now: float, was: float, direction: str) -> bool:
    """True when threshold `now` lets through more than threshold `was`, or either is not finite."""
    return not passes(now, was, direction)


def loosened_stage_gates(now: dict, was: dict) -> list[str]:
    """Stages of `was` ({stage: {"pcc", "nrmse"}}) whose gate in `now` is looser or missing."""
    return [stage for stage, g in was.items()
            if stage not in now or loosened(now[stage]["pcc"], g["pcc"], "min")
            or loosened(now[stage]["nrmse"], g["nrmse"], "max")]


def loosened_min_gates(now: dict, was: dict) -> list[str]:
    """Keys of `was` ({name: minimum}) whose minimum in `now` is lower or missing."""
    return [k for k, v in was.items() if k not in now or loosened(now[k], v, "min")]


def loosened_e2e_gates(now: dict, was: dict) -> list[str]:
    """Gates of `was` ({key: {"threshold", "direction"}}) removed, turned around, or with a looser threshold in `now`."""
    out = []
    for key, g in was.items():
        if key not in now:
            out.append(f"{key}: removed")
        elif now[key]["direction"] != g["direction"]:
            out.append(f"{key}: direction changed")
        elif loosened(now[key]["threshold"], g["threshold"], g["direction"]):
            out.append(f"{key}: threshold loosened")
    return out


def committed_json(path: Path, commit: str) -> dict | None:
    """`path` as committed at `commit` in its git checkout; None outside a checkout that has the commit (a copy
    without history cannot check the rule, and says so rather than passing)."""
    path = Path(path)
    try:
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=path.parent, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        rel = path.resolve().relative_to(Path(top).resolve())
        return json.loads(subprocess.check_output(["git", "show", f"{commit}:{rel.as_posix()}"], cwd=path.parent,
                                                  text=True, stderr=subprocess.DEVNULL))
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None
