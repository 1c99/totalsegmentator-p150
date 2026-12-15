#!/usr/bin/env python3
"""Write code/tt_totalseg/tests/test_e2e_device.gates.json from committed ttsim results, one gate set per profile;
thresholds come from test_e2e_device.THRESHOLDS and are only ever tightened there, with the evidence in its comment.

    python3 packaging/freeze_e2e_gates.py            # refuses if a value fails its threshold or a source is missing
    python3 packaging/freeze_e2e_gates.py --check    # exit 1 if the committed gates file differs from what this writes

value_at_freeze is the worst committed run of the gate (min for agreement, max for |Dice delta|). Also writes
packaging/evidence/sample_agreement.<profile>.json: the voxel label agreement of the sim run's sample label map
(examples/quickstart.py output) with the stored fp32 CPU reference label map.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tt_totalseg.tests.test_e2e_device import GATES_PATH, SAMPLE_REF_SEG, THRESHOLDS, gate_key  # noqa: E402

SOURCES = {
    "accurate": {"sample": ["packaging/evidence/sim_tt_accurate/quickstart.seg.nii.gz"],
                 "gate": ["eval/results_tt_accurate_gate_s0802.json"],
                 "heldout": ["eval/results_tt_accurate_held_out_s0829.json"]},
    "fast": {"sample": ["packaging/evidence/sim_tt_fast/quickstart.seg.nii.gz"],
             "gate": ["eval/results_tt_fast_gate_s0235.json", "eval/results_tt_fast_gate_s0802.json"]},
}
NOTE = ("Frozen from committed ttsim runs; never loosen. One gate set per profile (the `profile` field; keys of the "
        "default profile, accurate, carry no prefix, other profiles' keys are '<profile>:<split>.<metric>'); a profile or "
        "split with no committed "
        "run has no gate, and the device test fails rather than borrow another profile's. N = 1-2 CTs per split: the "
        "subset that fits the simulator. Voxel label agreement was 0.98 at the first freeze (2026-10-22/23) and was "
        "tightened to 0.995 on 2026-10-27 (test_e2e_device.THRESHOLDS): every committed run is >= 0.99796 and the "
        "committed broken-network control (eval/sim/stage_pcc_tt_fast_full_s0802_negctl.json, tile argmax agreement "
        "0.98868) passed 0.98 but fails 0.995. The fast gates were frozen on 2026-10-27 from the fast runs that were "
        "already committed (sample, gate s0802 and s0235); fast has no held-out run, so no held-out gate.")


def committed_at(rel: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%cI", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not out:
        sys.exit(f"{rel} is not committed; commit the run's output first")
    return out


def labels(path: Path) -> np.ndarray:
    import nibabel as nib
    return np.asanyarray(nib.load(path).dataobj)


def run_value(key: str, rel: str) -> float:
    if rel.endswith(".nii.gz"):
        return float((labels(ROOT / rel) == labels(SAMPLE_REF_SEG)).mean())
    (e,) = json.loads((ROOT / rel).read_text())["subjects"].values()
    if key.endswith("voxel_label_agreement"):
        return e["agreement_vs_cpu_fp32"]["voxel_label_agreement"]
    return abs(e["mean_dice_delta_vs_cpu_fp32"])


def build(write_evidence: bool) -> dict:
    rows, bad = {}, []
    for profile, splits in SOURCES.items():
        gates = {}
        for split, rels in splits.items():
            metrics = ["voxel_label_agreement"] if split == "sample" else ["voxel_label_agreement", "mean_dice_abs_delta"]
            for metric in metrics:
                key, t = f"{split}.{metric}", THRESHOLDS[metric]
                vals = [run_value(key, rel) for rel in rels]
                worst = min(vals) if t["direction"] == "min" else max(vals)
                ok = all((v >= t["threshold"]) if t["direction"] == "min" else (v <= t["threshold"]) for v in vals)
                bad += [] if ok else [f"{profile}.{key}={vals} vs {t['threshold']}"]
                gates[key] = {"profile": profile, "threshold": t["threshold"], "direction": t["direction"],
                              "metric": t["metric"], "value_at_freeze": worst,
                              "frozen_at": max(committed_at(r) for r in rels), "sources": sorted(rels)}
            if split == "sample" and write_evidence:
                out = ROOT / f"packaging/evidence/sample_agreement.{profile}.json"
                out.write_text(json.dumps({"voxel_label_agreement": vals[0], "profile": profile, "label_map": rels[0],
                                           "reference": "code/tt_totalseg/samples/totalseg_s0802_ct_3mm.reference.seg.nii.gz"},
                                          indent=1) + "\n")
        rows.update({gate_key(profile, k): v for k, v in sorted(gates.items())})
    if bad:
        sys.exit(f"refusing to freeze, failing values: {bad}")
    return {"version": 1, "note": NOTE, "gates": rows}


def main():
    if "--check" in sys.argv:
        want = json.dumps(build(write_evidence=False), indent=1) + "\n"
        same = GATES_PATH.read_text() == want
        print("e2e gates match their committed runs" if same else f"{GATES_PATH.name} differs from its committed runs")
        sys.exit(0 if same else 1)
    data = build(write_evidence=True)
    GATES_PATH.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data["gates"], indent=1))


if __name__ == "__main__":
    main()
