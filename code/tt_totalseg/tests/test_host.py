"""Host pre/post-processing and reference determinism. No TTNN, no device.

The end-to-end voxel parity against the upstream CLI lives in code/scripts/check_vs_upstream.py
because it needs a real CT and ~1 min of CPU per run.
"""
import hashlib
import json

import nibabel as nib
import numpy as np
import pytest
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

from tt_totalseg import config
from tt_totalseg.host.pipeline import preprocess, segment
from tt_totalseg.host.sliding_window import plan_tiles, sliding_window_logits
from tt_totalseg.reference.model import forward_with_stages, load_reference, make_patch_forward, stage_names


needs_weights = pytest.mark.skipif(not (config.MODEL_DIR / "fold_0" / "checkpoint_final.pth").is_file(), reason="task 297 weights not on disk")


@pytest.fixture(scope="module")
def bundle():
    if not (config.MODEL_DIR / "fold_0" / "checkpoint_final.pth").is_file():
        pytest.skip("task 297 weights not on disk")
    torch.set_num_threads(8)
    return load_reference()


class CheapNet(torch.nn.Module):
    """Deterministic stand-in with the real output channel count, so tiling tests run in seconds."""

    def __init__(self, n_out):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv3d(1, n_out, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


def test_sliding_window_bitwise_equals_nnunet_predictor(bundle):
    net = CheapNet(bundle.num_classes).eval()
    pred = nnUNetPredictor(tile_step_size=config.TILE_STEP_SIZE, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=False, device=torch.device("cpu"), allow_tqdm=False)
    pred.manual_initialization(net, bundle.plans_manager, bundle.configuration_manager, None,
                               bundle.dataset_json, "CheapNet", None)
    g = torch.Generator().manual_seed(1)
    data = torch.randn((1, 150, 100, 200), generator=g)
    ref = pred.predict_sliding_window_return_logits(data)
    ours = sliding_window_logits(data, make_patch_forward(net), bundle.patch_size, bundle.num_classes,
                                 config.TILE_STEP_SIZE, True)
    assert len(plan_tiles(data.shape[1:], bundle.patch_size, config.TILE_STEP_SIZE).slicers) == 2 * 1 * 2
    assert ours.dtype == ref.dtype == torch.half
    assert torch.equal(ours, ref)


def test_tile_plan_pads_small_volumes(bundle):
    plan = plan_tiles((89, 84, 102), bundle.patch_size, config.TILE_STEP_SIZE)
    assert plan.padded_shape == (112, 112, 128)
    assert len(plan.slicers) == 1


def _synthetic_ct():
    """Oblique-free but non-canonical (LPS, anisotropic) CT with a bright box, so geometry bugs show up."""
    data = np.full((120, 100, 60), -1000, dtype=np.int16)
    data[30:90, 20:70, 10:40] = 300
    affine = np.diag([-0.8, -0.8, 2.5, 1.0])
    affine[:3, 3] = [100.0, 80.0, -50.0]
    return nib.Nifti1Image(data, affine)


def test_preprocess_applies_ct_normalization(bundle):
    prep = preprocess(_synthetic_ct(), bundle)
    props = bundle.plans_manager.foreground_intensity_properties_per_channel["0"]
    lo = (props["percentile_00_5"] - props["mean"]) / props["std"]
    hi = (props["percentile_99_5"] - props["mean"]) / props["std"]
    assert prep.data.dtype == np.float32 and prep.data.ndim == 4
    assert prep.data.min() >= lo - 1e-5 and prep.data.max() <= hi + 1e-5
    assert prep.properties["spacing"] == [config.TARGET_SPACING_MM] * 3


def test_postprocess_restores_input_geometry(bundle):
    """A thresholding 'network' must give back the box in the caller's voxel grid and affine."""
    img = _synthetic_ct()
    thr = (0.0 - bundle.plans_manager.foreground_intensity_properties_per_channel["0"]["mean"]) / \
        bundle.plans_manager.foreground_intensity_properties_per_channel["0"]["std"]

    def fake_forward(x):
        logits = torch.zeros((1, bundle.num_classes, *x.shape[2:]))
        logits[:, 5] = (x[:, 0] > thr).float() * 10
        return logits

    seg, _ = segment(img, bundle, fake_forward)
    assert seg.shape == img.shape
    assert np.allclose(seg.affine, img.affine)
    pred = np.asanyarray(seg.dataobj) == 5
    gt = np.asanyarray(img.dataobj) > 0
    dice = 2 * (pred & gt).sum() / (pred.sum() + gt.sum())
    assert dice > 0.9, dice


def test_reference_is_deterministic_and_stage_hooks_are_complete(bundle):
    x = torch.randn(1, 1, 32, 32, 32, generator=torch.Generator().manual_seed(2))
    a = forward_with_stages(bundle.network, x)
    b = forward_with_stages(bundle.network, x)
    assert list(a) == ["input", *stage_names(bundle.network)]
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert a["logits"].shape == (1, 118, 32, 32, 32)


@needs_weights
def test_reference_pins_match_disk():
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(config.MODEL_DIR / "fold_0" / "checkpoint_final.pth") == config.TOTAL_FAST.checkpoint_sha256
    assert sha(config.MODEL_DIR / "plans.json") == config.TOTAL_FAST.plans_sha256


def test_goldens_manifest_matches_files():
    manifest = config.GOLDENS_DIR / "manifest.json"
    if not manifest.exists():
        pytest.skip("run code/scripts/make_goldens.py first")
    m = json.loads(manifest.read_text())
    checked = 0
    for entry in m["files"]:
        p = config.GOLDENS_DIR / entry["file"]
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"], entry["file"]
            checked += 1
    if checked == 0:
        pytest.skip("golden tensors not on disk (gitignored); rerun make_goldens.py")


@pytest.mark.parametrize("where, value", [("all", "nan"), ("one_voxel", "nan"), ("one_voxel", "inf"),
                                          ("one_voxel", "-inf")])
def test_sliding_window_refuses_non_finite_network_output(where, value):
    from tt_totalseg.host.sliding_window import NonFiniteOutput

    def nan_forward(x):
        out = torch.zeros(1, 3, *x.shape[2:])
        if where == "all":
            out[:] = float(value)
        else:
            out[0, 1, 0, 0, 0] = float(value)
        return out
    with pytest.raises(NonFiniteOutput, match="not finite"):
        sliding_window_logits(torch.zeros(1, 8, 8, 8), nan_forward, (8, 8, 8), 3, 0.5)


def test_non_finite_output_names_the_tile_that_produced_it():
    from tt_totalseg.host.sliding_window import NonFiniteOutput, plan_tiles
    n = len(plan_tiles((16, 8, 8), (8, 8, 8), 0.5).slicers)
    seen = []

    def nan_in_second_tile(x):
        seen.append(1)
        out = torch.zeros(1, 3, *x.shape[2:])
        if len(seen) == 2:
            out[0, 1, 0, 0, 0] = float("nan")
        return out
    with pytest.raises(NonFiniteOutput, match=f"tile 1 of {n}"):
        sliding_window_logits(torch.zeros(1, 16, 8, 8), nan_in_second_tile, (8, 8, 8), 3, 0.5)
    assert n > 2 and len(seen) == 2, "the tiles after the bad one still ran"


def test_sliding_window_refuses_an_fp16_accumulator_overflow():
    from tt_totalseg.host.sliding_window import NonFiniteOutput
    with pytest.raises(NonFiniteOutput, match="blended logits are not finite"):
        sliding_window_logits(torch.zeros(1, 8, 8, 8), lambda x: torch.full((1, 3, *x.shape[2:]), 1e30), (8, 8, 8), 3,
                              0.5, use_gaussian=False)


@pytest.mark.parametrize("dtype", [torch.half, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", None])
def test_all_finite_is_isfinite_all(dtype, value):
    from tt_totalseg.host.sliding_window import all_finite
    x = torch.randn(4, 9, 11).to(dtype)
    if value:
        x[2, 3, 5] = float(value)
    assert all_finite(x) is bool(torch.isfinite(x).all())
