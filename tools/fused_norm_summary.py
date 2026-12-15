#!/usr/bin/env python3
"""Collect the fused-InstanceNorm evidence into eval/sim/fused_norm_ttsim.json.

Reads the op-test rows (eval/logs/sim/fused_norm/*.jsonl, written by tests/test_fused_norm_device.py with
FUSED_NORM_EVIDENCE set), the reduced-tile stage PCC reports with and without the kernel, and the profile_ops
graph counts with and without it. Every number is from ttsim; none of them is a time.
    python3 tools/fused_norm_summary.py            # prints the summary, writes nothing
    python3 tools/fused_norm_summary.py --write    # writes eval/sim/fused_norm_ttsim.json
    python3 tools/fused_norm_summary.py --check    # read-only; exit 1 if the committed file is stale
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generated_output import add_output_args, emit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "eval" / "logs" / "sim" / "fused_norm"
SIM = ROOT / "eval" / "sim"
NORMS_PER_TILE_297 = 18
# Graph entries that launch no device program: frees, host-side weight prep, host->device copies, buffer allocation,
# and row-major reshape (a view here; the same 44 calls with and without the kernel).
NOT_DEVICE = {"Tensor::deallocate", "ttnn.deallocate", "ttnn.from_torch", "ttnn.experimental.prepare_conv3d_weights",
              "ttnn.allocate_tensor_on_device", "ttnn.reshape"}
NOT_NORM = {"ttnn.experimental.conv3d", "ttnn.permute", "ttnn.concat"}  # conv, upsample shuffle, skip concat


def rows():
    out = []
    for p in sorted(LOGS.glob("*.jsonl")):
        out += [dict(json.loads(line), source=str(p.relative_to(ROOT))) for line in p.read_text().splitlines() if line]
    return out


def _split(case):
    if "max_parts" not in case:
        return ""
    return "/one_core_per_column" if case["max_parts"] == 1 else "/row_split"


def op_tests(rs):
    res = {}
    for test in ("fused", "InstanceNormAct_fused_flag", "row_split_merge"):
        groups = {}
        for r in rs:
            if r["case"]["test"] == test:
                groups.setdefault(f"{test}/{r['case']['profile']}{_split(r['case'])}", []).append(r)
        for key, sel in sorted(groups.items()):
            res[key] = {"n_cases": len(sel), "all_pass": all(r["pass"] for r in sel),
                        "min_pcc": min(r["pcc"] for r in sel), "max_nrmse": max(r["nrmse"] for r in sel),
                        "max_abs_err_over_ref_max": max(r["max_abs_err"] / r["ref_max_abs"] for r in sel)}
    for test in ("negative_wrong_eps", "negative_skip_mean", "negative_skip_between", "composite"):
        for r in rs:
            if r["case"]["test"] == test:
                res[f"{test}/{r['case']['profile']}{_split(r['case'])}"] = {
                    k: r[k] for k in ("pcc", "nrmse", "max_abs_err", "pass")}
    return res


def stage_min(rep, prefix):
    return min(v["pcc"] for k, v in rep["stages"].items() if (k == "logits") == (prefix == "logits") and k.startswith(prefix))


def stages():
    res = {}
    for prof in ("fast", "accurate"):
        for tag, name in (("composite", f"stage_pcc_tt_{prof}_reduced_s0802.json"),
                          ("fused", f"stage_pcc_tt_{prof}_reduced_s0802_fusednorm.json")):
            p = SIM / name
            if p.is_file():
                rep = json.loads(p.read_text())
                res[f"{tag}/{prof}"] = {"file": str(p.relative_to(ROOT)), "all_pass": rep["all_pass"],
                                        "min_enc": stage_min(rep, "enc"), "min_dec": stage_min(rep, "dec"),
                                        "logits": stage_min(rep, "logits"),
                                        "tile_argmax_agreement": rep["tile_argmax_agreement"]}
    return res


def op_counts():
    res = {}
    for p in sorted(SIM.glob("profile_ops_sim_*.json")):
        rep = json.loads(p.read_text())
        key = f"{'fused' if rep.get('fused_norm') else 'composite'}/{rep['profile']}/{'x'.join(map(str, rep['tile']))}"
        norm_ops = sum(n for op, n in rep["op_counts"].items() if op not in NOT_DEVICE | NOT_NORM)
        res[key] = {"file": str(p.relative_to(ROOT)), "n_ops": rep["n_ops"], "op_counts": rep["op_counts"],
                    "norm_device_ops_per_norm": norm_ops / NORMS_PER_TILE_297}
    for k in [k for k in res if k.startswith("fused/")]:
        base = res.get("composite/" + k.split("/", 1)[1])
        if base:
            res[k]["graph_calls_removed_per_tile"] = base["n_ops"] - res[k]["n_ops"]
    return res


def main():
    ap = argparse.ArgumentParser()
    add_output_args(ap, SIM / "fused_norm_ttsim.json")
    a = ap.parse_args()
    rs = rows()
    out = {"note": "ttsim only. Accuracy and graph op counts; no timing. Speed on p150: not yet measured. n_ops counts "
                   "every top-level graph entry (frees and host calls too); norm_device_ops_per_norm counts only the "
                   "device ops of the norm path (see NOT_DEVICE / NOT_NORM in tools/fused_norm_summary.py).",
           "op_gate": {"pcc_min": 0.9999, "nrmse_max": 0.005, "max_abs_frac_of_ref_max": 1 / 128},
           "op_tests": op_tests(rs), "stage_pcc_reduced_s0802": stages(), "graph_op_counts": op_counts()}
    text = json.dumps(out, indent=1) + "\n"
    if not (a.check or a.write or a.out):
        print(text, end="")
    return emit(a, text, SIM / "fused_norm_ttsim.json")


if __name__ == "__main__":
    sys.exit(main())
