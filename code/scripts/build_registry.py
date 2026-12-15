"""Build code/tt_totalseg/variants/registry.json from the variant catalog and the downloaded weights.

  python code/scripts/fetch_variant_weights.py   # first
  python code/scripts/build_registry.py

Every field is read from an upstream file: TASK_CONFIGS (2.18.0), plans.json / dataset.json / checkpoint
(v2, v3, specialists), plans.pkl / checkpoint (v1, converted by variants/v1_convert.py), and the release
asset (url, zip sha256). Nothing is typed in by hand except the v1 table and licenses (see LICENSES).
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import WEIGHTS_DIR  # noqa: E402
from tt_totalseg.variants.catalog import all_variants, asset_for  # noqa: E402
from tt_totalseg.variants.registry import REGISTRY_JSON  # noqa: E402

MANIFEST = WEIGHTS_DIR.parent / "weights_manifest.json"
V1_LABELS = Path(__file__).resolve().parents[1] / "tt_totalseg" / "variants" / "v1_labels.json"
GH_RELEASES_API = "https://api.github.com/repos/wasserth/TotalSegmentator/releases?per_page=100"

# Weights licenses. GitHub release assets carry no license file of their own; the TotalSegmentator README
# (master, fetched 2026-10-22) lists every non-licensed task under "Openly available for any usage
# (Apache-2.0 license)", except brain_aneurysm, which it lists as CC BY-NC 4.0. The v1 zips are the
# Zenodo records, which state CC-BY-4.0.
APACHE = "Apache-2.0 (TotalSegmentator README: openly available for any usage)"
LICENSES = {"total_v1": "CC-BY-4.0 (Zenodo record metadata)",
            "brain_aneurysm": "CC-BY-NC-4.0 (TotalSegmentator README; no commercial license available)"}
STEP_SIZE_08 = {"total", "total_v3", "total_mr"}   # nnunet.py nnUNet_predict_image


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _folds(model_dir: Path, folds):
    on_disk = sorted(int(p.name.split("_")[1]) for p in model_dir.glob("fold_*") if p.is_dir())
    return on_disk if folds is None else list(folds)


def model_dir_exists(task_id: int, cfg: dict) -> bool:
    return (WEIGHTS_DIR / asset_for(task_id).foldername / f"{cfg['trainer']}__{cfg['plans'] or 'nnUNetPlans'}__{cfg['model']}").is_dir()


def v2_model(task_id: int, cfg: dict, man: dict) -> dict:
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    a = asset_for(task_id)
    plans_name = cfg["plans"] or "nnUNetPlans"
    rel = f"{a.foldername}/{cfg['trainer']}__{plans_name}__{cfg['model']}"
    d = WEIGHTS_DIR / rel
    assert d.is_dir(), f"{task_id}: missing {d}; on disk: {[p.name for p in (WEIGHTS_DIR / a.foldername).iterdir()]}"
    plans = json.loads((d / "plans.json").read_text())
    ds = json.loads((d / "dataset.json").read_text())
    pm = PlansManager(plans)
    cm = pm.get_configuration(cfg["model"])
    lm = pm.get_label_manager(ds)
    folds = _folds(d, cfg["folds"])
    ckpts, trainer_names, mirror = {}, set(), set()
    for f in folds:
        p = d / f"fold_{f}" / "checkpoint_final.pth"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        trainer_names.add(ck["trainer_name"])
        mirror.add(json.dumps(ck.get("inference_allowed_mirroring_axes")))
        assert ck["init_args"]["configuration"] == cfg["model"], f"{task_id}: ckpt config {ck['init_args']['configuration']}"
        ckpts[str(f)] = {"path": str(p.relative_to(WEIGHTS_DIR)), "sha256": sha256(p), "bytes": p.stat().st_size}
    assert trainer_names == {cfg["trainer"]}, f"{task_id}: checkpoint trainer {trainer_names} != config {cfg['trainer']}"
    return {
        "key": f"{task_id}:{rel.split('/', 1)[1]}", "task_id": task_id, "dataset_name": plans["dataset_name"],
        "weights": {"url": a.url, "release_tag": a.release_tag, "zip_sha256": man["zip_sha256"], "zip_bytes": man["zip_bytes"],
                    "model_dir": rel, "plans_sha256": sha256(d / "plans.json"), "dataset_json_sha256": sha256(d / "dataset.json"),
                    "checkpoints": ckpts, "format": "nnunetv2"},
        "trainer": cfg["trainer"], "plans_name": plans_name, "configuration": cfg["model"], "folds": folds,
        "network_class_name": cm.network_arch_class_name, "arch_kwargs": cm.network_arch_init_kwargs,
        "_kw_requires_import": list(cm.network_arch_init_kwargs_req_import),
        "patch_size": list(cm.patch_size), "spacing_zyx": list(cm.spacing), "conv_dim": len(cm.patch_size),
        "num_input_channels": determine_num_input_channels(pm, cm, ds), "num_classes": lm.num_segmentation_heads,
        "labels": ds["labels"], "has_regions": lm.has_regions, "channel_names": ds["channel_names"],
        "normalization_schemes": list(cm.normalization_schemes),
        "mirroring": {"inference": False, "trainer_allowed_axes": [json.loads(m) for m in sorted(mirror)]},
    }


def v1_model(task_id: int, man: dict, v1_labels: dict) -> dict:
    from tt_totalseg.variants.v1_convert import arch_block, load_v1
    a = asset_for(task_id)
    root = WEIGHTS_DIR / "v1" / a.foldername
    (d,) = [p for p in root.iterdir() if p.is_dir() and "__" in p.name]
    m = load_v1(d)
    cls, kwargs, req = arch_block(m)
    if task_id == 256:
        names = v1_labels["total"]
    else:
        names = v1_labels["parts"][v1_labels["taskid_to_part"][str(task_id)]]
    assert len(names) + 1 == m.num_classes, f"{task_id}: {len(names)} names vs {m.num_classes} classes"
    labels = {"background": 0, **{v: int(k) for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))}}
    ck = d / "fold_0" / "model_final_checkpoint.model"
    return {
        "key": f"{task_id}:{d.name}__3d_fullres", "task_id": task_id, "dataset_name": a.foldername,
        "weights": {"url": a.url, "release_tag": a.release_tag, "zip_sha256": man["zip_sha256"], "zip_bytes": man["zip_bytes"],
                    "zenodo": man["zenodo"], "model_dir": str(d.relative_to(WEIGHTS_DIR)), "plans_sha256": sha256(d / "plans.pkl"),
                    "checkpoints": {"0": {"path": str(ck.relative_to(WEIGHTS_DIR)), "sha256": sha256(ck), "bytes": ck.stat().st_size}},
                    "format": "nnunetv1 (converted at load by tt_totalseg.variants.v1_convert)"},
        "trainer": m.trainer, "plans_name": d.name.split("__")[1], "configuration": "3d_fullres", "folds": [0],
        "network_class_name": cls, "arch_kwargs": kwargs, "_kw_requires_import": req,
        "patch_size": m.patch_size, "spacing_zyx": m.spacing, "conv_dim": 3,
        "num_input_channels": m.plans["num_modalities"], "num_classes": m.num_classes, "labels": labels, "has_regions": False,
        "channel_names": {str(k): v for k, v in m.plans["modalities"].items()},
        "normalization_schemes": [str(v) for v in m.plans["normalization_schemes"].values()],
        "mirroring": {"inference": False, "trainer_allowed_axes": "n/a (nomirror trainer)"},
        "v1": {"source_network": "nnunet.network_architecture.generic_UNet.Generic_UNet", "nnunet_version": "1.7.1",
               "inference_aggregation": "softmax probabilities (nnU-Net v1), not logits"},
    }


def unreferenced_assets(referenced: set) -> list:
    """Release assets that look like segmentation weights but no 2.18.0 task (or the v1 table) uses."""
    import urllib.request
    rel = json.loads(urllib.request.urlopen(GH_RELEASES_API).read())
    out = []
    for r in rel:
        for asset in r["assets"]:
            stem = asset["name"].removesuffix(".zip")
            if stem.startswith(("Dataset", "Task")) and stem not in referenced:
                out.append({"release": r["tag_name"], "asset": asset["name"], "bytes": asset["size"]})
    return out


def main() -> None:
    from totalsegmentator.registry import get_task_classes, package_version, task_modality
    import nnunetv2  # noqa: F401
    from importlib.metadata import version
    man = json.loads(MANIFEST.read_text())
    v1_labels = json.loads(V1_LABELS.read_text())
    included, excluded = all_variants()
    models, variants = {}, []
    for v in included:
        keys = []
        missing = [tid for tid in v.task_ids if v.generation != "v1" and not model_dir_exists(tid, v.config)]
        if missing:
            excluded.append({"task": v.name, "task_ids": v.task_ids, "reason": f"weights zip for {missing} ships no "
                             f"{v.config['trainer']}__{v.config['plans']}__{v.config['model']} model; upstream would fail"})
            continue
        for tid in v.task_ids:
            entry = v1_model(tid, man[str(tid)], v1_labels) if v.generation == "v1" else v2_model(tid, v.config, man[str(tid)])
            models.setdefault(entry["key"], entry)
            keys.append(entry["key"])
        cfg = v.config
        res = cfg["resample"]
        variants.append({
            "name": v.name, "task": v.task, "sub_mode": v.sub_mode, "generation": v.generation,
            "model_size": next((n.split()[-1] for n in v.notes if n.startswith("--model_size")), "big" if v.task == "total_v3" else None),
            "modality": "CT" if v.generation == "v1" else task_modality(v.task),
            "license": LICENSES.get(v.task, APACHE), "commercial": False,
            "resample_mm_xyz": None if res is None else ([float(res)] * 3 if isinstance(res, (int, float)) else [float(r) for r in res]),
            "step_size": 0.5 if v.generation == "v1" else (0.8 if v.task in STEP_SIZE_08 else 0.5),
            "use_gaussian": True, "tta": False,
            "input_resampling_order": 3 if v.generation == "v1" else 1,   # 1.5.7 nnunet.py order=3; 2.18.0 resampling_order=1
            "crop": cfg["crop"], "crop_addon": cfg["crop_addon"], "crop_model": cfg["crop_model"], "robust_crop": cfg["robust_crop"],
            "cascade": cfg["cascade"], "remove_outside": cfg["remove_outside"],
            "parts": keys, "combine": "part label maps written in task-id order, later parts overwrite (nnunet.py lut)" if len(keys) > 1 else None,
            "output_classes": ({str(k): n for k, n in v1_labels["total"].items()} if v.generation == "v1"
                               else {str(k): n for k, n in get_task_classes(v.task).items()}),
            "upstream_config": {k: cfg[k] for k in ("trainer", "plans", "model", "folds", "resample")},
            "notes": v.notes,
        })
        print(f"{v.name:32s} {len(keys)} part(s) {[models[k]['network_class_name'].rsplit('.', 1)[-1] for k in keys][0]}", flush=True)
    referenced = {asset_for(m["task_id"]).foldername for m in models.values()}
    out = {
        "schema": 1, "generated_by": "code/scripts/build_registry.py",
        "upstream": {"totalsegmentator": package_version(), "nnunetv2": version("nnunetv2"),
                     "dynamic_network_architectures": version("dynamic-network-architectures"), "nnunet_v1": version("nnunet")},
        "weights_root": "$TT_TOTALSEG_DATA/weights",
        "variants": variants, "models": models, "excluded": excluded,
        "unreferenced_release_assets": unreferenced_assets(referenced),
    }
    REGISTRY_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {REGISTRY_JSON}: {len(variants)} variants, {len(models)} models, {len(excluded)} excluded")


if __name__ == "__main__":
    main()
