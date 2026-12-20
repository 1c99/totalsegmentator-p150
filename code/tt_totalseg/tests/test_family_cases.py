"""Host only: the family stage-PCC cases cover every served architecture family, each reduced tile is a legal input
for its family's strides, and each negative control breaks a transposed conv that a flip can change."""
import json
from math import prod

import pytest
import torch

from tt_totalseg import config
from tt_totalseg.api import serve_refusal
from tt_totalseg.tests.test_arch import registry_block
from tt_totalseg.tests.test_family_pcc_device import FAMILY_CASES, MANIFEST, REGISTRY, negative_control
from tt_totalseg._vendor.tt_med_common.unet.arch import build_torch, parse_block
from tt_totalseg.variants.registry import load_registry

ARCH_FAMILIES = config.PORT_ROOT / "eval" / "arch_families.json"


def _served_families() -> set:
    reg = load_registry()
    family_of = {m["model"]: f["family"] for f in json.loads(ARCH_FAMILIES.read_text()) for m in f["models"]}
    return {family_of[p.key] for name in reg.variants if not serve_refusal(reg, name)
            for p in reg.variant(name).parts}


def _family(f: str):
    fam = json.loads(MANIFEST.read_text())["families"][f]
    m = json.loads(REGISTRY.read_text())["models"][fam["model"]]
    return fam, registry_block(m), m


def test_every_served_family_has_a_case():
    assert _served_families() <= set(FAMILY_CASES)


@pytest.mark.parametrize("f", sorted(FAMILY_CASES))
def test_reduced_tile_is_legal_for_the_family(f):
    reduced = FAMILY_CASES[f]["reduced"]
    if reduced is None:
        return
    fam, block, _ = _family(f)
    strides = torch.tensor(parse_block(block).strides)
    step = strides.prod(0).tolist()
    assert all(r % s == 0 for r, s in zip(reduced, step)), (reduced, step)
    assert all(r <= p for r, p in zip(reduced, fam["patch_size"])), (reduced, fam["patch_size"])
    assert min(r // s for r, s in zip(reduced, step)) >= 2, "bottleneck under 2 voxels on an axis"
    assert prod(reduced) < prod(fam["patch_size"])


@pytest.mark.parametrize("f", sorted(k for k, c in FAMILY_CASES.items() if c["neg_control"] == "mirrored_taps"))
def test_mirrored_taps_control_changes_one_multi_tap_transposed_conv(f):
    _, block, m = _family(f)
    torch.manual_seed(0)
    sd = build_torch(block, 1, 2).state_dict()
    bad = negative_control(f, sd)
    changed = [k for k in sd if not torch.equal(sd[k], bad[k])]
    key = f"decoder.transpconvs.{FAMILY_CASES[f]['neg_stage']}.weight"
    assert changed == [key]
    assert prod(sd[key].shape[2:]) > 1


@pytest.mark.parametrize("f", ["F11", "F1"])
def test_load_family_gives_a_state_dict_the_block_accepts(f):
    """v1 checkpoints (F7, F11) keep nnU-Net v1 keys under 'state_dict'; the family loader converts them."""
    from tt_totalseg.tests.test_family_pcc_device import load_family
    from tt_totalseg._vendor.tt_med_common.unet.arch import load_torch
    fam, m = _family(f)[0], _family(f)[2]
    if not (config.WEIGHTS_DIR / m["weights"]["checkpoints"][str(fam["fold"])]["path"]).exists():
        pytest.skip("weights not fetched")
    _, block, sd = load_family(f)
    load_torch(block, sd)
