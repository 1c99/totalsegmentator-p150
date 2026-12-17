"""Every registry entry parses, its weights match the recorded sha256, and it instantiates on CPU through
dynamic_network_architectures with load_state_dict(strict=True)."""
import hashlib
import json

import pytest
import torch

from tt_totalseg.variants.registry import REGISTRY_JSON, load_registry

REG = load_registry()
FOLDS = [(k, c.fold) for k, m in REG.models.items() for c in m.checkpoints]
# The weight store leaves a .lock in the cache root even when no download finished.
needs_weights = pytest.mark.skipif(not (REG.weights_root.is_dir()
                                        and any(not p.name.startswith(".") for p in REG.weights_root.iterdir())),
                                   reason="weights not downloaded")


def _need(path):
    """Skip when this test's own weight file is missing: a cache can hold only the variants a user downloaded."""
    if not path.is_file():
        pytest.skip(f"weights not downloaded: {path}")
    return path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def test_registry_shape():
    data = json.loads(REGISTRY_JSON.read_text())
    assert len(REG.variants) == len(data["variants"]) and len(REG.models) == len(data["models"])
    for v in REG.variants.values():
        assert v.parts and v.output_classes, v.name
        assert v.modality in ("CT", "MR"), v.name
        assert v.raw["commercial"] is False
        if len(v.parts) > 1:  # upstream combines parts by class name (class_map_parts lut)
            part_names = {n for p in v.parts for n in p.labels if n != "background"}
            assert set(v.output_classes.values()) <= part_names | {"vertebrae_L6"}, (v.name, set(v.output_classes.values()) - part_names)
        else:  # single model: upstream names output label i by class_map[task][i]
            assert max(v.output_classes) <= v.parts[0].num_classes - 1, v.name
    for e in REG.excluded:
        assert e["reason"], e


def test_every_included_task_is_non_commercial():
    from totalsegmentator.map_tasks_config import TASK_CONFIGS
    for v in REG.variants.values():
        assert not TASK_CONFIGS.get(v.task, {}).get("commercial", False), v.name


@needs_weights
@pytest.mark.parametrize("key,fold", FOLDS, ids=[f"{k.split(':')[0]}-{k.split('__')[1]}-f{f}" for k, f in FOLDS])
def test_instantiates_strict(key, fold):
    part = REG.models[key]
    path = _need(REG.checkpoint_path(part, fold))
    assert _sha256(path) == [c for c in part.checkpoints if c.fold == fold][0].sha256
    net = REG.build_network(part, fold)
    assert type(net).__name__ == part.network_class_name.rsplit(".", 1)[-1]
    assert net.decoder.seg_layers[-1].out_channels == part.num_classes
    first_conv = next(m for m in net.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)))
    assert first_conv.in_channels == part.num_input_channels


@needs_weights
def test_v1_conversion_exact_and_detectable():
    pytest.importorskip("nnunet.network_architecture.generic_UNet", reason="nnU-Net v1 (nnunet) not installed")
    from tt_totalseg.variants.v1_convert import build_generic_unet, convert, load_v1
    part = REG.models[[k for k, m in REG.models.items() if m.task_id == 256][0]]
    m = load_v1(_need(REG.checkpoint_path(part, 0)).parents[1])
    v1, (v2, _) = build_generic_unet(m), convert(m)
    x = torch.randn(1, 1, 64, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        assert torch.equal(v1(x), v2(x))
        v2.decoder.seg_layers[-1].bias.add_(1e-4)
        assert not torch.equal(v1(x), v2(x)), "negative control: a perturbed converted net must differ"


ENGINE_BLOCK_KEYS = {"network_class_name", "arch_kwargs", "_kw_requires_import"}   # nnU-Net v2 plans "architecture" block


@needs_weights
@pytest.mark.parametrize("key", [k for k, m in REG.models.items() if not m.is_v1])
def test_arch_block_is_the_upstream_plans_block(key):
    """The engine (wt-engine tt/arch.py build_torch) reads `_kw_requires_import`; a renamed key leaves conv_op a string."""
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    raw = json.loads(REGISTRY_JSON.read_text())["models"][key]
    assert ENGINE_BLOCK_KEYS <= set(raw) and "arch_kwargs_req_import" not in raw
    part = REG.models[key]
    cm = PlansManager(str(_need(REG.weights_root / part.model_dir / "plans.json"))).get_configuration(raw["configuration"])
    assert raw["network_class_name"] == cm.network_arch_class_name
    assert raw["arch_kwargs"] == json.loads(json.dumps(cm.network_arch_init_kwargs))
    assert raw["_kw_requires_import"] == list(cm.network_arch_init_kwargs_req_import)
