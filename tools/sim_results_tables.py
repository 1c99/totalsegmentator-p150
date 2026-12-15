"""SIM_RESULTS.md from committed JSON: tools/SIM_RESULTS.template.md with each {{name}} replaced by a
table built from eval/sim/*.json, eval/sim/families/*.json and eval/results_tt_*.json.

  python3 tools/sim_results_tables.py            # prints the render, writes nothing
  python3 tools/sim_results_tables.py --write    # writes SIM_RESULTS.md
  python3 tools/sim_results_tables.py --check    # read-only; exit 1 if SIM_RESULTS.md is stale
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generated_output import add_output_args, emit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "eval" / "sim"
SAMPLE_ORDER = {"s0802": 0, "s0235": 1, "s0450": 2}


def _load(paths):
    return [(p, json.loads(p.read_text())) for p in sorted(paths)]


def stage_table(reports) -> str:
    """One column per report; rows are stages, then argmax agreement, pass, sim time, worst NRMSE."""
    cols = [f"{r.get('sample', r.get('family'))}{' fused norm' if r.get('fused_norm') else ''}{' NEG' if r['neg_control'] else ''}"
            for _, r in reports]
    stages = list(reports[0][1]["stages"])
    out = ["| stage | gate | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for stage in stages:
        cells = []
        for _, r in reports:
            s = r["stages"][stage]
            cells.append(f"{s['pcc']:.6f}{'' if s['pass'] else ' **FAIL**'}")
        out.append(f"| {stage} | {reports[0][1]['stages'][stage]['gate']} | " + " | ".join(cells) + " |")
    out.append(f"| tile argmax agreement | {reports[0][1]['tile_argmax_gate']} | " +
               " | ".join(f"{r['tile_argmax_agreement']:.5f}" for _, r in reports) + " |")
    out.append("| all pass | | " + " | ".join("yes" if r["all_pass"] else "**no**" for _, r in reports) + " |")
    out.append("| worst stage NRMSE | | " + " | ".join(f"{max(s['nrmse'] for s in r['stages'].values()):.4f}" for _, r in reports) + " |")
    out.append("| sim forward + readback, s | | " + " | ".join(f"{r['sim_seconds']['forward_with_readback']:.0f}" for _, r in reports) + " |")
    out.append("")
    out.append("Sources: " + ", ".join(f"`{p.relative_to(ROOT)}`" for p, _ in reports) + ".")
    return "\n".join(out)


def task297(tile: str, profile: str) -> str:
    rs = [(p, r) for p, r in _load(SIM.glob("stage_pcc_tt_*.json"))
          if r["tile"] == tile and r["profile"] == profile and not r.get("fused_norm")]
    if not rs:
        return f"_No {tile}-tile {profile} report committed._"
    rs.sort(key=lambda pr: (pr[1]["neg_control"], SAMPLE_ORDER.get(pr[1]["sample"], 9)))
    return f"Tile {'x'.join(map(str, rs[0][1]['tile_shape']))}.\n\n" + stage_table(rs)


def family(tile: str) -> str:
    rs = _load((SIM / "families").glob(f"stage_pcc_tt_*_{tile}_*.json"))
    if not rs:
        return f"_No {tile}-tile family report committed._"
    blocks = []
    for fam in sorted({r["family"] for _, r in rs}):
        for prof in ("fast", "accurate"):
            sel = sorted([(p, r) for p, r in rs if r["family"] == fam and r["profile"] == prof], key=lambda pr: pr[1]["neg_control"])
            if sel:
                r0 = sel[0][1]
                blocks.append(f"**{fam}, {prof}.** Model `{r0['model']}` ({r0['variant']}), tile "
                              f"{'x'.join(map(str, r0['tile_shape']))}.\n\n" + stage_table(sel))
    return "\n\n".join(blocks)


def end_to_end() -> str:
    rows = ["| subject | split | profile | network input | voxel label agreement vs fp32 | mean Dice tt | mean Dice delta vs fp32 | min per-organ Dice(tt, fp32) | sim wall, s | source |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for p, r in _load(ROOT.glob("eval/results_tt_*.json")):
        for sid, s in r["subjects"].items():
            a = s["agreement_vs_cpu_fp32"]
            rows.append(f"| {sid} | {s['split']} | {r['profile']} | {'x'.join(map(str, s['network_input_shape']))} | "
                        f"{a['voxel_label_agreement']:.5f} | {s['mean_dice_present']:.4f} | {s['mean_dice_delta_vs_cpu_fp32']:+.4f} | "
                        f"{a['min_dice_vs_other']:.4f} | {s['seconds_wall']:.0f} | `{p.relative_to(ROOT)}` |")
    return "\n".join(rows)


def variants_e2e() -> str:
    rows = ["| variant | parts (family) | subject | profile | network input | voxel label agreement vs fp32 | mean Dice delta vs fp32 | mean Dice(tt, fp32) over classes | min per-class Dice(tt, fp32) | negative control | gate | sim wall, s | source |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    gates = json.loads((ROOT / "code" / "tt_totalseg" / "tests" / "test_e2e_variants.gates.json").read_text())
    fam = {m["model"]: f["family"] for f in json.loads((ROOT / "eval" / "arch_families.json").read_text()) for m in f["models"]}
    runs = _load((SIM / "variants").glob("results_tt_*.json"))
    if not runs:
        return "_No variant device run committed._"
    for p, r in sorted(runs, key=lambda pr: (pr[1]["neg_control"] is not None, pr[1]["variant"])):
        for sid, s in r["subjects"].items():
            a = s["agreement_vs_cpu_fp32"]
            d = s.get("mean_dice_delta_vs_cpu_fp32")
            parts = ", ".join(f"{k.split(':')[0]} ({fam[k]})" for k in s["network_input_shapes"])
            shapes = "; ".join("x".join(map(str, v)) for v in s["network_input_shapes"].values())
            key = f"{r['variant']}:{r['profile']}:{sid}"
            rel = p.relative_to(ROOT).as_posix()
            pend = gates.get("pending_negative_control", {}).get(key)
            if r["neg_control"]:
                gate = ("passes the thresholds, controls nothing" if rel in gates.get("passing_negative_controls", {})
                        else "fails the thresholds")
            elif key in gates["gates"]:
                gate = "frozen, passes"
            elif rel in {x["source"] for x in gates["failed_first_runs"].get(key, {}).get("reruns", [])}:
                gate = "re-run of a failed first run, no gate"
            elif key in gates["failed_first_runs"]:
                gate = "failed at first run, no gate"
            elif pend and pend["source"] == rel:
                gate = f"green, pending a failing negative control for {', '.join(pend['missing_families'])}"
            elif gates.get("held_out_checks", {}).get(key, {}).get("source") == rel:
                gate = f"held-out check, not a gate ({'passes' if gates['held_out_checks'][key]['passes'] else 'fails'})"
            else:
                gate = "not frozen"
            rows.append(f"| {r['variant']} | {parts} | {sid} ({s['split']}) | {r['profile']} | {shapes} | "
                        f"{a['voxel_label_agreement']:.5f} | {'no ground truth class' if d is None else f'{d:+.4f}'} | "
                        f"{a['mean_dice_vs_other']:.4f} | {a['min_dice_vs_other']:.4f} | {'**yes**' if r['neg_control'] else 'no'} | {gate} | "
                        f"{s['seconds_wall']:.0f} | `{p.relative_to(ROOT)}` |")
    return "\n".join(rows)


def op_counts() -> str:
    out = []
    for p, r in _load(SIM.glob("profile_ops_*.json")):
        norm = "fused-norm generic_op" if r.get("fused_norm") else "composite InstanceNorm"
        out.append(f"`{p.relative_to(ROOT)}`: {r['n_ops']} top-level TTNN graph calls per {'x'.join(map(str, r['tile']))} tile "
                   f"({r['profile']}, {norm}, {r['mode']} mode).\n")
        out.append("| op | count |\n|---|---|")
        out += [f"| `{k}` | {v} |" for k, v in sorted(r["op_counts"].items(), key=lambda kv: -kv[1])]
    return "\n".join(out)


def fused_norm() -> str:
    path = SIM / "fused_norm_ttsim.json"
    if not path.is_file():
        return "_No fused-norm evidence committed._"
    ev = json.loads(path.read_text())
    out = [f"Summary `{path.relative_to(ROOT)}` (written by `tools/fused_norm_summary.py --write`). Op gate: PCC >= "
           f"{ev['op_gate']['pcc_min']}, NRMSE <= {ev['op_gate']['nrmse_max']}, max abs error <= max|ref| / 128.", "",
           "| op test | cases | pass | min PCC | max NRMSE | max abs err / max abs ref |", "|---|---|---|---|---|---|"]
    for k, v in ev["op_tests"].items():
        if "n_cases" in v:
            out.append(f"| {k} | {v['n_cases']} | {'yes' if v['all_pass'] else '**no**'} | {v['min_pcc']:.6f} | "
                       f"{v['max_nrmse']:.5f} | {v['max_abs_err_over_ref_max']:.5f} |")
    out += ["", "| control or comparison | PCC | NRMSE | max abs err | passes the op gate | expected |", "|---|---|---|---|---|---|"]
    for k, v in ev["op_tests"].items():
        if "n_cases" not in v:
            expect = ("–" if k.startswith("composite") else
                      "yes (one core has no between-part term)" if k.endswith("one_core_per_column") else "no")
            out.append(f"| {k} | {v['pcc']:.6f} | {v['nrmse']:.5f} | {v['max_abs_err']:.4f} | "
                       f"{'yes' if v['pass'] else 'no'} | {expect} |")
    oc = ev.get("graph_op_counts", {})
    if oc:
        out += ["", "Device ops of the norm path per norm, counted from the graph captures (frees, host calls, buffer "
                "allocation and row-major reshapes excluded; see `NOT_DEVICE` in `tools/fused_norm_summary.py`):", "",
                "| capture | graph calls per tile | norm device ops per norm |", "|---|---|---|"]
        out += [f"| {k} | {v['n_ops']} | {v['norm_device_ops_per_norm']:g} |" for k, v in oc.items()]
    reps = [(p, r) for p, r in _load(SIM.glob("stage_pcc_tt_*_reduced_s0802*.json"))
            if r.get("fused_norm") or not r["neg_control"]]
    for profile in ("fast", "accurate"):
        rs = sorted([(p, r) for p, r in reps if r["profile"] == profile],
                    key=lambda pr: (bool(pr[1].get("fused_norm")), pr[1]["neg_control"]))
        if any(r.get("fused_norm") for _, r in rs):
            out += ["", f"Task 297 reduced tile, {profile}, composite vs fused norm (frozen stage gates):", "", stage_table(rs)]
    return "\n".join(out)


TABLES = {
    "full_fast": lambda: task297("full", "fast"), "full_accurate": lambda: task297("full", "accurate"),
    "reduced_fast": lambda: task297("reduced", "fast"), "reduced_accurate": lambda: task297("reduced", "accurate"),
    "family_reduced": lambda: family("reduced"), "family_full": lambda: family("full"),
    "end_to_end": end_to_end, "variants_e2e": variants_e2e, "op_counts": op_counts, "fused_norm": fused_norm,
}


def render() -> str:
    tpl = (Path(__file__).parent / "SIM_RESULTS.template.md").read_text()
    return re.sub(r"\{\{(\w+)\}\}", lambda m: TABLES[m.group(1)](), tpl)


def main():
    ap = argparse.ArgumentParser()
    add_output_args(ap, ROOT / "SIM_RESULTS.md")
    a = ap.parse_args()
    text = render()
    if not (a.check or a.write or a.out):
        print(text, end="")
    return emit(a, text, ROOT / "SIM_RESULTS.md")


if __name__ == "__main__":
    sys.exit(main())
