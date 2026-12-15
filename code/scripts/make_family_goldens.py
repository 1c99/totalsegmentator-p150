"""fp32 CPU per-stage goldens for one fixed tile per architecture family (eval/arch_families.json).

  python code/scripts/make_family_goldens.py            # all families
  python code/scripts/make_family_goldens.py F3 F4      # some

Representative model: the first family member used by a headline variant (HEADLINE), else the first member.
Input: the gate subject of the matching modality (CT s0802, MR s1204), preprocessed exactly as that variant
does (variant_pipeline), then the middle tile of the sliding-window plan. Stages: input, encoder stem (ResEnc
only), enc{i}, dec{i}.up, dec{i}, logits, tile argmax. Full .npy go to $DATA/goldens_families/<family>/
(not committed); code/tt_totalseg/tests/goldens_families/manifest.json (committed) records shape, sha256
and stats; eval/golden_crops/<family>.small.npz (committed, not shipped) holds the 8^3 center crop of every
stage (6^3 if 8^3 exceeds 5 MB).
"""
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from totalsegmentator.alignment import as_closest_canonical
from totalsegmentator.resampling import change_spacing

from tt_totalseg import config
from tt_totalseg.host.pipeline import _nifti_roundtrip, _read_like_nnunet
from tt_totalseg.host.sliding_window import plan_tiles
from tt_totalseg.host.variant_pipeline import load_part
from tt_totalseg.reference.model import set_deterministic
from tt_totalseg.variants.registry import load_registry

HEADLINE = ["total/fast", "total/fastest", "total/default", "total_v3/fast", "total_v3/fastest", "total_v3/default",
            "total_v3/fast:small", "total_v3/default:small", "total_v1/fast", "total_v1/default", "total_mr/fast",
            "total_mr/fastest", "total_mr/default"]
IMAGES = {"CT": config.EVAL_DATA_DIR / "s0802" / "ct.nii.gz", "MR": config.DATA_ROOT / "eval_mr" / "s1204" / "mri.nii.gz"}
OUT_BIG = config.DATA_ROOT / "goldens_families"
OUT_SMALL = config.PORT_ROOT / "code" / "tt_totalseg" / "tests" / "goldens_families"
OUT_CROPS = config.GOLDEN_CROPS_DIR
FAMILIES_JSON = config.PORT_ROOT / "eval" / "arch_families.json"
SMALL_LIMIT = 5_000_000   # committed files stay under 5 MB


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def center_crop(a: np.ndarray, k: int = 8) -> np.ndarray:
    return a[(slice(None), slice(None)) + tuple(slice(max(s // 2 - k // 2, 0), s // 2 - k // 2 + k) for s in a.shape[2:])]


def stage_modules(net) -> dict:
    named = {}
    if hasattr(net.encoder, "stem") and net.encoder.stem is not None:
        named["stem"] = net.encoder.stem
    for i, st in enumerate(net.encoder.stages):
        named[f"enc{i}"] = st
    for i in range(len(net.decoder.stages)):
        named[f"dec{i}.up"] = net.decoder.transpconvs[i]
        named[f"dec{i}"] = net.decoder.stages[i]
    named["logits"] = net.decoder.seg_layers[-1]
    return named


@torch.inference_mode()
def forward_with_stages(net, x) -> dict:
    out = {"input": x.clone()}
    hs = [m.register_forward_hook(lambda m, i, o, n=n: out.__setitem__(n, o.detach().clone())) for n, m in stage_modules(net).items()]
    try:
        y = net(x)
    finally:
        for h in hs:
            h.remove()
    assert torch.equal(y, out["logits"]), "logits hook must equal network output"
    return out


def representative(reg, fam) -> tuple:
    keys = [m["model"] for m in fam["models"]]
    for vname in HEADLINE:
        v = reg.variants.get(vname)
        if v:
            for p in v.parts:
                if p.key in keys:
                    return p.key, v
    v = next(v for v in reg.variants.values() if any(p.key == keys[0] for p in v.parts))
    return keys[0], v


def tile_for(variant, rt, image: Path = None) -> tuple:
    image = image or IMAGES[variant.modality]
    img = nib.load(image)
    can = as_closest_canonical(nib.Nifti1Image(img.get_fdata(), img.affine))
    if variant.resample_mm_xyz is not None:
        can = change_spacing(can, list(variant.resample_mm_xyz), order=variant.raw["input_resampling_order"], dtype=np.int32, nr_cpus=1)
    data, props = _read_like_nnunet(_nifti_roundtrip(can))
    data, _, _ = DefaultPreprocessor(verbose=False).run_case_npy(data, None, props, rt.plans_manager, rt.configuration_manager, rt.dataset_json)
    ps = list(rt.part.patch_size)
    padded, _ = pad_nd_image(torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)), ps, "constant", {"value": 0}, True, None)
    plan = plan_tiles(data.shape[1:], ps, variant.step_size)
    idx = len(plan.slicers) // 2
    sl = plan.slicers[idx]
    return torch.clone(padded[sl][None], memory_format=torch.contiguous_format), {
        "image": str(image).replace(str(config.DATA_ROOT), "$TT_TOTALSEG_DATA"), "network_input_volume_shape": list(data.shape[1:]),
        "padded_shape": list(plan.padded_shape), "n_tiles": len(plan.slicers), "tile_index": idx, "tile_start": [s.start for s in sl[1:]]}


def main() -> None:
    set_deterministic(8)
    reg = load_registry()
    fams = json.loads(FAMILIES_JSON.read_text())
    want = set(sys.argv[1:]) or {f["family"] for f in fams}
    OUT_SMALL.mkdir(parents=True, exist_ok=True)
    OUT_CROPS.mkdir(parents=True, exist_ok=True)
    man_path = OUT_SMALL / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {
        "command": "python code/scripts/make_family_goldens.py", "torch": torch.__version__, "dtype": "float32", "device": "cpu",
        "layout": "NCDHW (torch); TTNN code must permute to NDHWC before comparing", "big_files_root": "$TT_TOTALSEG_DATA/goldens_families",
        "families": {}}
    for fam in fams:
        if fam["family"] not in want:
            continue
        key, variant = representative(reg, fam)
        rt = load_part(reg, reg.models[key])
        net = reg.build_network(rt.part, rt.part.folds[0])
        tile, info = tile_for(variant, rt)
        stages = forward_with_stages(net, tile)
        d = OUT_BIG / fam["family"]
        d.mkdir(parents=True, exist_ok=True)
        files, small = [], {}
        for name, t in stages.items():
            a = t.numpy()
            np.save(d / f"{name}.npy", a)
            small[name] = center_crop(a)
            files.append({"file": f"{fam['family']}/{name}.npy", "stage": name, "shape": list(a.shape), "dtype": str(a.dtype),
                          "bytes": int(a.nbytes), "sha256": sha256(d / f"{name}.npy"),
                          "mean": float(a.mean()), "std": float(a.std()), "abs_max": float(np.abs(a).max())})
        argmax = stages["logits"].argmax(1).to(torch.uint8).numpy()
        np.save(d / "tile_argmax.npy", argmax)
        files.append({"file": f"{fam['family']}/tile_argmax.npy", "stage": "tile_argmax", "shape": list(argmax.shape), "dtype": "uint8",
                      "bytes": int(argmax.nbytes), "sha256": sha256(d / "tile_argmax.npy"), "labels_present": int(len(np.unique(argmax)))})
        crop = 8
        np.savez_compressed(OUT_CROPS / f"{fam['family']}.small.npz", **small)
        if (OUT_CROPS / f"{fam['family']}.small.npz").stat().st_size > SMALL_LIMIT:
            crop = 6
            np.savez_compressed(OUT_CROPS / f"{fam['family']}.small.npz", **{k: center_crop(t.numpy(), crop) for k, t in stages.items()})
        manifest["families"][fam["family"]] = {
            "model": key, "variant": variant.name, "network_class_name": rt.part.network_class_name,
            "checkpoint_sha256": rt.part.checkpoints[0].sha256, "fold": rt.part.folds[0], "patch_size": list(rt.part.patch_size),
            **info, "small_center_crop": crop, "small_npz_sha256": sha256(OUT_CROPS / f"{fam['family']}.small.npz"), "files": files}
        man_path.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"{fam['family']} {key} via {variant.name}: tile {info['tile_index']}/{info['n_tiles']}, {len(stages)} stages, "
              f"{sum(f['bytes'] for f in files) / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
