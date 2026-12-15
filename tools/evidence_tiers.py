"""Per-variant device-evidence table for the card, from committed runs only:
end to end (eval/results_tt_*.json for total/fast, eval/sim/variants/results_tt_*.json), stage PCC (eval/sim/stage_pcc_tt_*.json
for model 297, eval/sim/families/stage_pcc_tt_*.json). Negative controls are not evidence and are skipped.

  .venv/bin/python tools/evidence_tiers.py               # prints the table
  .venv/bin/python tools/evidence_tiers.py --write-card  # replaces the table in tt-model.yaml card.performance
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
MODEL_297 = "297:nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"
VARIANT_GATES = ROOT / "code" / "tt_totalseg" / "tests" / "test_e2e_variants.gates.json"


def served_variants() -> list:
    import os
    from tt_totalseg.api import serve_refusal
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    os.environ["TOTALSEG_ALLOW_NONCOMMERCIAL"] = "1"
    try:
        return [n for n in reg.variants if serve_refusal(reg, n) is None]
    finally:
        del os.environ["TOTALSEG_ALLOW_NONCOMMERCIAL"]


def _json(pattern):
    return [json.loads(p.read_text()) for p in sorted(ROOT.glob(pattern))]


def committed_evidence():
    """(e2e: variant -> {(subject, profile)}, pcc: family -> {model}, pcc_runs: model -> {(tile, profile)})."""
    e2e, pcc, pcc_runs = {}, {}, {}
    for r in _json("eval/results_tt_*.json"):
        e2e.setdefault("total/fast", set()).update((s, r["profile"]) for s in r["subjects"])
    for r in _json("eval/sim/variants/results_tt_*.json"):
        if not r["neg_control"]:
            e2e.setdefault(r["variant"], set()).update((s, r["profile"]) for s in r["subjects"])
    for r in _json("eval/sim/stage_pcc_tt_*.json"):
        if not r["neg_control"] and r["all_pass"]:
            pcc.setdefault("F3", set()).add(MODEL_297)
            pcc_runs.setdefault(MODEL_297, set()).add((r["tile"], r["profile"], r["sample"]))
    for r in _json("eval/sim/families/stage_pcc_tt_*.json"):
        if not r["neg_control"] and r["all_pass"]:
            pcc.setdefault(r["family"], set()).add(r["model"])
            pcc_runs.setdefault(r["model"], set()).add((r["tile"], r["profile"], r["family"]))
    return e2e, pcc, pcc_runs


def failed_runs() -> dict:
    """(variant, profile, subject) -> its failed_first_runs record: end-to-end runs that failed the frozen thresholds."""
    g = json.loads(VARIANT_GATES.read_text())
    return {tuple(k.rsplit(":", 2)): {**rec, "thresholds": g["thresholds"]} for k, rec in g["failed_first_runs"].items()}


def failure(rec) -> str:
    t = rec["thresholds"]
    if rec["mean_dice_abs_delta"] is not None and rec["mean_dice_abs_delta"] > t["mean_dice_abs_delta_max"]:
        return f"mean Dice \\|Δ\\| {rec['mean_dice_abs_delta']:.4f} > {t['mean_dice_abs_delta_max']}"
    return f"voxel agreement {rec['voxel_label_agreement']:.5f} < {t['voxel_label_agreement_min']}"


def tier(variant, parts, fam, e2e, pcc, failed=()) -> str:
    runs = e2e.get(variant, ())
    if any((variant, p, s) not in failed for s, p in runs):
        return "device end to end"
    if runs:
        return "device end to end, failed gate"
    if all(p in pcc.get(fam[p], ()) for p in parts):
        return "device stage PCC, same model"
    missing = sorted({fam[p] for p in parts if not pcc.get(fam[p])})
    if not missing:
        return "device stage PCC, same family"
    return f"contract only ({', '.join(missing)})"


def part_label(key, fam) -> str:
    """Model id, plus the plans name when the id alone is ambiguous (836 exists with two plans: F3 and F4)."""
    mid = key.split(":")[0]
    if sum(k.split(":")[0] == mid for k in fam) < 2 or key.split("__")[1] == "nnUNetPlans":
        return mid
    return f"{mid} {key.split('__')[1]}"


def render() -> str:
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    fam = {m["model"]: f["family"] for f in json.loads((ROOT / "eval" / "arch_families.json").read_text()) for m in f["models"]}
    e2e, pcc, pcc_runs = committed_evidence()
    failed = failed_runs()
    rows = ["| variant | parts (family) | end to end on ttsim: subjects (profile), N | stage PCC on ttsim: model (tiles, profile) | tier |",
            "| --- | --- | --- | --- | --- |"]
    for name in served_variants():
        parts = [p.key for p in reg.variant(name).parts]
        runs = sorted(e2e.get(name, ()))
        e2e_cell = (", ".join(f"{s} ({p}, failed gate: {failure(failed[name, p, s])})" if (name, p, s) in failed
                              else f"{s} ({p})" for s, p in runs) + f"; N = {len({s for s, _ in runs})}") if runs else "none"
        models = sorted({m for p in parts for m in pcc.get(fam[p], ())}, key=lambda m: int(m.split(":")[0]))
        pcc_cell = "; ".join(
            f"{part_label(m, fam)} ({fam[m]}, " + ", ".join(sorted({f'{t} tile' for t, _, _ in pcc_runs[m]})) + ", "
            + "/".join(sorted({p for _, p, _ in pcc_runs[m]})) + ")" for m in models) or "none"
        part_cell = ", ".join(f"{part_label(p, fam)} ({fam[p]})" for p in parts)
        rows.append(f"| `{name}` | {part_cell} | {e2e_cell} | {pcc_cell} | {tier(name, parts, fam, e2e, pcc, failed)} |")
    return "\n".join(rows)


def write_card():
    """Replace the run of card lines that starts with this table's header row by the current render."""
    path = ROOT / "tt-model.yaml"
    lines = path.read_text().split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.startswith("    | variant | parts (family) |"))
    end = start
    while end < len(lines) and lines[end].startswith("    |"):
        end += 1
    lines[start:end] = ["    " + row for row in render().split("\n")]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    write_card() if "--write-card" in sys.argv else print(render())
