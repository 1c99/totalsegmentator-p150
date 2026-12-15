#!/usr/bin/env python3
"""Every number in tt-model.yaml card.performance / card.limitations, read from committed result files.

    python3 packaging/card_numbers.py            # prints the values, writes nothing
    python3 packaging/card_numbers.py --write    # also writes packaging/CARD_SOURCES.md
    python3 packaging/card_numbers.py --check    # read-only; fails unless CARD_SOURCES.md is current and every
                                                 # value appears in the card text

The card is written by hand from this output; --check is the guard that the two never drift.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generated_output import add_output_args, emit  # noqa: E402

SOURCES = ROOT / "packaging" / "CARD_SOURCES.md"
STAGES_297 = ["enc0", "enc1", "enc2", "enc3", "enc4", "dec0.up", "dec0", "dec1.up", "dec1", "dec2.up", "dec2", "dec3.up",
              "dec3"]
STAGES_F4 = ["stem", *[f"enc{i}" for i in range(6)], *[f"dec{i}{s}" for i in range(5) for s in (".up", "")]]


def load(rel):
    return json.loads((ROOT / rel).read_text())


def subject(rel, sid):
    return load(rel)["subjects"][sid]


def f4(x):
    return f"{x:.4f}"


def f5(x):
    return f"{x:.5f}"


def f6(x):
    return f"{x:.6f}"


def build():
    rows = []

    def add(name, value, rel, key):
        rows.append((name, value, rel, key))

    fp32 = "eval/results_fp32_cpu.json"
    for profile, rel in (("fast", "eval/results_tt_fast_gate_s0802.json"), ("accurate", "eval/results_tt_accurate_gate_s0802.json")):
        e = subject(rel, "s0802")
        add(f"s0802 voxel agreement, {profile}", f5(e["agreement_vs_cpu_fp32"]["voxel_label_agreement"]), rel,
            "subjects.s0802.agreement_vs_cpu_fp32.voxel_label_agreement")
        add(f"s0802 mean Dice, {profile}", f4(e["mean_dice_present"]), rel, "subjects.s0802.mean_dice_present")
        add(f"s0802 |mean Dice delta|, {profile}", f4(abs(e["mean_dice_delta_vs_cpu_fp32"])), rel,
            "subjects.s0802.mean_dice_delta_vs_cpu_fp32")
        add(f"s0802 min per-organ Dice(tt, fp32), {profile}", f4(e["agreement_vs_cpu_fp32"]["min_dice_vs_other"]), rel,
            "subjects.s0802.agreement_vs_cpu_fp32.min_dice_vs_other")
    e = subject("eval/results_tt_fast_gate_s0235.json", "s0235")
    add("s0235 voxel agreement, fast", f5(e["agreement_vs_cpu_fp32"]["voxel_label_agreement"]),
        "eval/results_tt_fast_gate_s0235.json", "subjects.s0235.agreement_vs_cpu_fp32.voxel_label_agreement")
    add("s0235 mean Dice, fast", f4(e["mean_dice_present"]), "eval/results_tt_fast_gate_s0235.json",
        "subjects.s0235.mean_dice_present")
    add("s0235 |mean Dice delta|, fast", f4(abs(e["mean_dice_delta_vs_cpu_fp32"])), "eval/results_tt_fast_gate_s0235.json",
        "subjects.s0235.mean_dice_delta_vs_cpu_fp32")
    add("s0235 min per-organ Dice(tt, fp32), fast", f4(e["agreement_vs_cpu_fp32"]["min_dice_vs_other"]),
        "eval/results_tt_fast_gate_s0235.json", "subjects.s0235.agreement_vs_cpu_fp32.min_dice_vs_other")
    for sid in ("s0802", "s0235", "s0829"):
        add(f"{sid} mean Dice, fp32", f4(subject(fp32, sid)["mean_dice_present"]), fp32, f"subjects.{sid}.mean_dice_present")
    s = load(fp32)["summary"]
    add("gate split mean Dice, fp32", f4(s["gate"]["mean_of_subject_mean_dice"]), fp32, "summary.gate.mean_of_subject_mean_dice")
    add("held-out split mean Dice, fp32", f4(s["held_out"]["mean_of_subject_mean_dice"]), fp32,
        "summary.held_out.mean_of_subject_mean_dice")

    held = "eval/results_tt_accurate_held_out_s0829.json"
    if (ROOT / held).is_file():
        e = subject(held, "s0829")
        add("s0829 voxel agreement, accurate", f5(e["agreement_vs_cpu_fp32"]["voxel_label_agreement"]), held,
            "subjects.s0829.agreement_vs_cpu_fp32.voxel_label_agreement")
        add("s0829 mean Dice, accurate", f4(e["mean_dice_present"]), held, "subjects.s0829.mean_dice_present")
        add("s0829 |mean Dice delta|, accurate", f4(abs(e["mean_dice_delta_vs_cpu_fp32"])), held,
            "subjects.s0829.mean_dice_delta_vs_cpu_fp32")
        add("s0829 min per-organ Dice(tt, fp32), accurate", f4(e["agreement_vs_cpu_fp32"]["min_dice_vs_other"]), held,
            "subjects.s0829.agreement_vs_cpu_fp32.min_dice_vs_other")
    for profile in ("accurate", "fast"):
        rel = f"packaging/evidence/sample_agreement.{profile}.json"
        if (ROOT / rel).is_file():
            add(f"sample voxel agreement, {profile}", f5(load(rel)["voxel_label_agreement"]), rel, "voxel_label_agreement")

    variants = load("eval/variants/summary.json")
    for v in ("total/default", "total/fastest", "total_v1/fast", "total_v3/default", "total_v3/default:small",
              "total_v3/fast", "total_v3/fast:small", "total_v3/fastest", "total_mr/default", "total_mr/fast",
              "total_mr/fastest"):
        d = variants["variants"][v]["summary"]["held_out"]
        add(f"{v} held-out mean Dice, fp32 (N={d['n_subjects']})", f4(d["mean_of_subject_mean_dice"]),
            "eval/variants/summary.json", f"variants.{v}.summary.held_out.mean_of_subject_mean_dice")

    for profile in ("fast", "accurate"):
        reps = [load(f"eval/sim/stage_pcc_tt_{profile}_full_{sid}.json") for sid in ("s0802", "s0235", "s0450")]
        src = f"eval/sim/stage_pcc_tt_{profile}_full_{{s0802,s0235,s0450}}.json"
        add(f"297 encoder min PCC, {profile}", f6(min(r["stages"][k]["pcc"] for r in reps for k in STAGES_297 if k.startswith("enc"))),
            src, "min stages.enc*.pcc")
        add(f"297 decoder min PCC, {profile}", f6(min(r["stages"][k]["pcc"] for r in reps for k in STAGES_297 if k.startswith("dec"))),
            src, "min stages.dec*.pcc")
        add(f"297 logits min PCC, {profile}", f6(min(r["stages"]["logits"]["pcc"] for r in reps)), src, "min stages.logits.pcc")
        add(f"297 tile argmax min, {profile}", f5(min(r["tile_argmax_agreement"] for r in reps)), src, "min tile_argmax_agreement")
        r = load(f"eval/sim/families/stage_pcc_tt_{profile}_full_F4.json")
        src = f"eval/sim/families/stage_pcc_tt_{profile}_full_F4.json"
        add(f"F4 encoder min PCC, {profile}", f6(min(r["stages"][k]["pcc"] for k in STAGES_F4 if not k.startswith("dec"))),
            src, "min stages.{stem,enc*}.pcc")
        add(f"F4 decoder min PCC, {profile}", f6(min(r["stages"][k]["pcc"] for k in STAGES_F4 if k.startswith("dec"))),
            src, "min stages.dec*.pcc")
        add(f"F4 logits PCC, {profile}", f6(r["stages"]["logits"]["pcc"]), src, "stages.logits.pcc")
        add(f"F4 tile argmax, {profile}", f5(r["tile_argmax_agreement"]), src, "tile_argmax_agreement")

    neg = "eval/sim/stage_pcc_tt_fast_full_s0802_negctl.json"
    r = load(neg)
    add("neg 297 dec3.up PCC, fast full", f6(r["stages"]["dec3.up"]["pcc"]), neg, "stages.dec3.up.pcc")
    add("neg 297 logits PCC, fast full", f6(r["stages"]["logits"]["pcc"]), neg, "stages.logits.pcc")
    neg = "eval/sim/stage_pcc_tt_accurate_reduced_s0802_negctl.json"
    add("neg 297 dec3.up PCC, accurate reduced", f6(load(neg)["stages"]["dec3.up"]["pcc"]), neg, "stages.dec3.up.pcc")
    neg = "eval/sim/families/stage_pcc_tt_fast_reduced_F4_negctl.json"
    r = load(neg)
    add("neg F4 dec3 PCC, fast reduced", f6(r["stages"]["dec3"]["pcc"]), neg, "stages.dec3.pcc")
    add("neg F4 tile argmax, fast reduced", f5(r["tile_argmax_agreement"]), neg, "tile_argmax_agreement")
    g = load("code/tt_totalseg/tests/test_pcc_device.gates.json")
    add("PCC gate enc/dec", str(g["stage_pcc_min"]["enc"]), "code/tt_totalseg/tests/test_pcc_device.gates.json", "stage_pcc_min.enc")
    add("PCC gate logits", str(g["stage_pcc_min"]["logits"]), "code/tt_totalseg/tests/test_pcc_device.gates.json", "stage_pcc_min.logits")
    add("argmax gate", str(g["tile_argmax_agreement_min"]), "code/tt_totalseg/tests/test_pcc_device.gates.json",
        "tile_argmax_agreement_min")
    for rel, tag in (("eval/sim/variants/results_tt_fast_total_v3_fastest_s0802.json", "total_v3/fastest fast"),
                     ("eval/sim/variants/results_tt_fast_total_fastest_s0802.json", "total/fastest fast")):
        e = subject(rel, "s0802")
        add(f"{tag} s0802 voxel agreement", f5(e["agreement_vs_cpu_fp32"]["voxel_label_agreement"]), rel,
            "subjects.s0802.agreement_vs_cpu_fp32.voxel_label_agreement")
        if tag.startswith("total_v3"):
            add(f"{tag} s0802 |mean Dice delta| (failed gate)", f"{abs(e['mean_dice_delta_vs_cpu_fp32']):.5f}", rel,
                "subjects.s0802.mean_dice_delta_vs_cpu_fp32")
    e2e = [(f"eval/{p.relative_to(ROOT / 'eval').as_posix()}", sid, s)
           for p in sorted([*(ROOT / "eval").glob("results_tt_*.json"), *(ROOT / "eval/sim/variants").glob("results_tt_*.json")])
           if not p.stem.endswith("_negctl")
           for sid, s in json.loads(p.read_text())["subjects"].items()]
    src = "eval/results_tt_*.json, eval/sim/variants/results_tt_*.json (not *_negctl)"
    agr = [s["agreement_vs_cpu_fp32"]["voxel_label_agreement"] for _, _, s in e2e]
    add("variant e2e voxel agreement, min", f5(min(agr)), src, "min subjects.*.agreement_vs_cpu_fp32.voxel_label_agreement")
    add("variant e2e voxel agreement, max", f5(max(agr)), src, "max subjects.*.agreement_vs_cpu_fp32.voxel_label_agreement")
    dd = [abs(s["mean_dice_delta_vs_cpu_fp32"]) for _, _, s in e2e if s.get("mean_dice_delta_vs_cpu_fp32") is not None]
    add("variant e2e |mean Dice delta|, max", f"{max(dd):.5f}", src, "max |subjects.*.mean_dice_delta_vs_cpu_fp32|")
    add("variant e2e min per-organ Dice(tt, fp32)", f4(min(s["agreement_vs_cpu_fp32"]["min_dice_vs_other"] for _, _, s in e2e)),
        src, "min subjects.*.agreement_vs_cpu_fp32.min_dice_vs_other")
    fams = load("eval/arch_families.json")
    params = {m["task_id"]: m["params_m"] for f in fams for m in f["models"]}
    add("task 297 parameters (M)", f"{params[297]:.1f}", "eval/arch_families.json", "models[task_id=297].params_m")
    reg = load("code/tt_totalseg/variants/registry.json")
    add("registry models", str(len(reg["models"])), "code/tt_totalseg/variants/registry.json", "len(models)")
    add("registry variants", str(len(reg["variants"])), "code/tt_totalseg/variants/registry.json", "len(variants)")
    fn = "eval/sim/fused_norm_ttsim.json"
    ev = load(fn)
    ops_t = ev["op_tests"]
    for test, profile in (("composite", "fast"), ("composite", "accurate"), ("fused", "fast"), ("fused", "accurate")):
        key = f"{test}/{profile}" + ("" if test == "composite" else "/row_split")
        field = "nrmse" if test == "composite" else "max_nrmse"
        add(f"fused-norm op test NRMSE, {test}, {profile}", f5(ops_t[key][field]), fn, f"op_tests.{key}.{field}")
    for ctl in ("negative_wrong_eps/fast", "negative_skip_mean/fast", "negative_skip_between/fast/row_split"):
        add(f"fused-norm {ctl} NRMSE", f"{ops_t[ctl]['nrmse']:.2f}", fn, f"op_tests.{ctl}.nrmse")
    st = ev["stage_pcc_reduced_s0802"]
    for tag in ("composite/fast", "fused/fast", "composite/accurate", "fused/accurate"):
        add(f"reduced tile logits PCC, {tag}", f6(st[tag]["logits"]), fn, f"stage_pcc_reduced_s0802.{tag}.logits")
    for tag in ("composite/fast", "fused/fast"):
        add(f"reduced tile argmax agreement, {tag}", f5(st[tag]["tile_argmax_agreement"]), fn,
            f"stage_pcc_reduced_s0802.{tag}.tile_argmax_agreement")
    oc = ev["graph_op_counts"]
    for tag in ("composite/accurate/112x112x128", "fused/accurate/112x112x128"):
        add(f"TTNN calls per tile, {tag}", str(oc[tag]["n_ops"]), fn, f"graph_op_counts.{tag}.n_ops")
    for tag in ("composite/accurate/112x112x128", "composite/fast/112x112x128", "fused/accurate/112x112x128"):
        add(f"norm device ops per norm, {tag}", f"{oc[tag]['norm_device_ops_per_norm']:g}", fn,
            f"graph_op_counts.{tag}.norm_device_ops_per_norm")
    return rows


def card_text():
    import yaml
    card = yaml.safe_load((ROOT / "tt-model.yaml").read_text())["card"]
    return "\n".join(str(card.get(k) or "") for k in ("description", "performance", "limitations", "usage"))


def main():
    ap = argparse.ArgumentParser()
    add_output_args(ap, SOURCES)
    a = ap.parse_args()
    rows = build()
    lines = ["# Card sources", "",
             "Generated by `python3 packaging/card_numbers.py --write`. Every number in `card.performance` and "
             "`card.limitations` of `tt-model.yaml`, with the committed file and key it is read from. "
             "`--check` (read-only) fails when this file is stale or a value is missing from the card.", "",
             "| quantity | value | file | key |", "| --- | --- | --- | --- |"]
    lines += [f"| {n} | {v} | `{rel}` | `{k}` |" for n, v, rel, k in rows]
    for n, v, _, _ in rows:
        print(f"{n:48s} {v}")
    status = emit(a, "\n".join(lines) + "\n", SOURCES)
    if a.check:
        text = card_text()
        missing = [(n, v) for n, v, _, _ in rows if not re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", text)]
        print(f"check: {len(rows) - len(missing)} of {len(rows)} values found in the card; missing: {missing}")
        return 1 if missing or status else 0
    return status


if __name__ == "__main__":
    sys.exit(main())
