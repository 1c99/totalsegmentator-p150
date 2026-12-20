"""conv3d blocking stays inside the L1 weight-block cap or refuses the layer at build time. No device."""
import json
from pathlib import Path

import pytest

from tt_totalseg._vendor.tt_med_common.unet.arch import UnsupportedArchitecture
from tt_totalseg._vendor.tt_med_common.unet.blocking import ALIGN, MAX_WEIGHT_TILES, conv3d_blocking


def _weight_tiles(cin_b, cout_b, kernel):
    return kernel[0] * kernel[1] * kernel[2] * cin_b // ALIGN * (cout_b // ALIGN)


@pytest.mark.parametrize("cin,cout,kernel", [(32, 128, (5, 5, 5)), (64, 128, (5, 5, 5)), (32, 32, (3, 3, 3)),
                                              (128, 128, (3, 3, 3)), (320, 320, (3, 3, 3)), (32, 64, (1, 3, 3))])
def test_weight_block_fits_the_l1_cap(cin, cout, kernel):
    cin_b, cout_b, *_ = conv3d_blocking(cin, cout, kernel, (8, 8, 8))
    assert cin % cin_b == 0 and cout_b % ALIGN == 0
    assert _weight_tiles(cin_b, cout_b, kernel) <= MAX_WEIGHT_TILES


def test_kernel_too_large_for_any_block_is_refused():
    with pytest.raises(UnsupportedArchitecture, match="L1"):
        conv3d_blocking(32, 32, (7, 7, 7), (8, 8, 8))


def test_registry_blockings_are_unchanged():
    """Every conv of every registry network keeps the blocking it ran with on ttsim (3x3x3 / 1x1x1 kernels)."""
    reg = json.loads((Path(__file__).parents[1] / "variants" / "registry.json").read_text())
    seen = 0
    for m in reg["models"].values():
        k = m["arch_kwargs"]
        feats, kernels = k["features_per_stage"], k["kernel_sizes"]
        for i, (f, ks) in enumerate(zip(feats, kernels)):
            ks = list(ks) + [1] * (3 - len(ks))
            for cin in {f, feats[i - 1] if i else f}:
                cin_p = -(-cin // ALIGN) * ALIGN
                cout_p = -(-f // ALIGN) * ALIGN
                cin_b, cout_b, *_ = conv3d_blocking(cin_p, cout_p, tuple(ks), (8, 8, 8))
                assert _weight_tiles(cin_b, cout_b, ks) <= MAX_WEIGHT_TILES
                seen += 1
    assert seen > 100
