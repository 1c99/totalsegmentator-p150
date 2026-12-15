"""Dump fp32 CPU per-stage goldens for one fixed network-input tile from each of 3 gate CTs.

  python code/scripts/make_goldens.py

Per sample: input tile [1,1,112,112,128], enc0..enc4, dec{i}.up (transposed conv), dec{i}, logits
[1,118,112,112,128], and the tile argmax (uint8). Large .npy files are
gitignored; goldens/manifest.json (committed) records shape, dtype, sha256 and summary stats of each,
and eval/golden_crops/<sample>.small.npz (committed, not shipped) holds an 8^3 center crop of every stage.
The tile is the middle entry of the sliding-window plan, so it lies inside the body.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image

from tt_totalseg import config
from tt_totalseg.host.pipeline import preprocess
from tt_totalseg.host.sliding_window import plan_tiles
from tt_totalseg.reference.model import forward_with_stages, load_reference, set_deterministic

SAMPLES = 3


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def center_crop(a: np.ndarray, k: int = 8) -> np.ndarray:
    sl = tuple(slice(None) for _ in a.shape[:2]) + tuple(slice(max(s // 2 - k // 2, 0), s // 2 - k // 2 + k) for s in a.shape[2:])
    return a[sl]


def main() -> None:
    set_deterministic(8)
    bundle = load_reference()
    gate = json.loads(config.SPLITS_JSON.read_text())["gate"][:SAMPLES]
    config.GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"command": "python code/scripts/make_goldens.py", "torch": torch.__version__, "dtype": "float32",
                "device": "cpu", "checkpoint_sha256": config.TOTAL_FAST.checkpoint_sha256,
                "layout": "NCDHW (torch); TTNN code must permute to NDHWC before comparing",
                "samples": {}, "files": []}
    for sid in gate:
        prep = preprocess(nib.load(config.EVAL_DATA_DIR / sid / "ct.nii.gz"), bundle)
        padded, _ = pad_nd_image(torch.from_numpy(prep.data), bundle.patch_size, "constant", {"value": 0}, True, None)
        plan = plan_tiles(prep.data.shape[1:], bundle.patch_size, config.TILE_STEP_SIZE)
        idx = len(plan.slicers) // 2
        sl = plan.slicers[idx]
        tile = torch.clone(padded[sl][None], memory_format=torch.contiguous_format)
        stages = forward_with_stages(bundle.network, tile)
        manifest["samples"][sid] = {"network_input_volume_shape": list(prep.data.shape[1:]),
                                    "padded_shape": list(plan.padded_shape), "n_tiles": len(plan.slicers),
                                    "tile_index": idx, "tile_start": [s.start for s in sl[1:]]}
        small = {}
        for name, t in stages.items():
            a = t.numpy()
            fname = f"{sid}.{name}.npy"
            np.save(config.GOLDENS_DIR / fname, a)
            small[name] = center_crop(a)
            manifest["files"].append({"file": fname, "sample": sid, "stage": name, "shape": list(a.shape),
                                      "dtype": str(a.dtype), "bytes": int(a.nbytes),
                                      "sha256": sha256(config.GOLDENS_DIR / fname),
                                      "mean": float(a.mean()), "std": float(a.std()),
                                      "abs_max": float(np.abs(a).max())})
        np.savez_compressed(config.GOLDENS_DIR / f"{sid}.small.npz", **small)
        argmax = stages["logits"].argmax(1).to(torch.uint8).numpy()
        np.save(config.GOLDENS_DIR / f"{sid}.tile_argmax.npy", argmax)
        manifest["files"].append({"file": f"{sid}.tile_argmax.npy", "sample": sid, "stage": "tile_argmax",
                                  "shape": list(argmax.shape), "dtype": "uint8", "bytes": int(argmax.nbytes),
                                  "sha256": sha256(config.GOLDENS_DIR / f"{sid}.tile_argmax.npy"),
                                  "labels_present": int(len(np.unique(argmax)))})
        print(f"{sid}: tile {idx}/{len(plan.slicers)} at {manifest['samples'][sid]['tile_start']}, "
              f"{len(stages)} stages", flush=True)
    (config.GOLDENS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    config.COMMITTED_GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    config.GOLDEN_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.GOLDENS_DIR / "manifest.json", config.COMMITTED_GOLDENS_DIR / "manifest.json")
    for sid in manifest["samples"]:
        shutil.copy2(config.GOLDENS_DIR / f"{sid}.small.npz", config.GOLDEN_CROPS_DIR / f"{sid}.small.npz")
    total = sum(f["bytes"] for f in manifest["files"])
    print(f"wrote {len(manifest['files'])} files, {total / 1e9:.2f} GB, manifest {config.GOLDENS_DIR / 'manifest.json'}")


if __name__ == "__main__":
    sys.exit(main())
