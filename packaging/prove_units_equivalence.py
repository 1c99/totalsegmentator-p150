#!/usr/bin/env python3
"""Proof on the host CPU (fp32) that per-part unit runs combined by packaging/harvest_e2e.py give the label map of one
whole-variant run: eval_variants.py whole, then --part for every part, then segment_variant with the saved logits.

    .venv/bin/python packaging/prove_units_equivalence.py [--variant total_mr/default --data mr --subject s0505]
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
_spec = importlib.util.spec_from_file_location("harvest_e2e_proof", ROOT / "packaging" / "harvest_e2e.py")
hv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hv)
OUT = ROOT / "eval" / "preds" / "units_equivalence"


def run(*a):
    cmd = [sys.executable, "scripts/eval_variants.py", *a]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT / "code", check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="total_mr/default")
    ap.add_argument("--data", default="mr")
    ap.add_argument("--subject", default="s0505")
    a = ap.parse_args()
    from tt_totalseg.host.variant_pipeline import load_part, segment_variant
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    v = reg.variant(a.variant)
    tag = v.name.replace("/", "_").replace(":", "_")
    base = ["--variant", v.name, "--data", a.data, "--subjects", a.subject]
    whole = OUT / f"{tag}_{a.subject}_whole.json"
    if not whole.exists():
        run(*base, "--out", str(whole))
    tensors = {}
    for p in v.parts:
        for f in (p.folds if len(p.folds) > 1 else [None]):
            u = OUT / f"{tag}_{a.subject}_p{p.task_id}{'' if f is None else f'_f{f}'}.json"
            if not u.exists():
                run(*base, "--part", p.key, *([] if f is None else ["--fold", str(f)]), "--out", str(u))
            meta = json.loads(u.read_text())
            arr = np.load(u.parent / meta["logits"])
            assert hv.hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest() == meta["logits_sha256"]
            tensors[(p.key, 0 if f is None else p.folds.index(f))] = hv.torch.from_numpy(arr)
    img, _ = hv.ev.load_image(hv.SimpleNamespace(sample=None, data=a.data), hv.ev.DATASETS[a.data], a.subject)
    r = segment_variant(img, v, [load_part(reg, p) for p in v.parts], window=hv.unit_window(tensors))
    got = hv.ev.label_map_sha256(np.asanyarray(r.seg.dataobj))
    w = json.loads(whole.read_text())["subjects"][a.subject]
    want = w["label_map_sha256"]
    ref = np.asanyarray(nib.load(Path(json.loads(whole.read_text())["pred_dir"]) / f"{a.subject}.nii.gz").dataobj)
    diff = int((np.asanyarray(r.seg.dataobj) != ref).sum())
    print(json.dumps({"variant": v.name, "subject": a.subject, "units": len(tensors), "whole_label_map_sha256": want,
                      "combined_label_map_sha256": got, "voxels_differing": diff, "equal": got == want}, indent=1))
    sys.exit(0 if got == want else 1)


if __name__ == "__main__":
    main()
