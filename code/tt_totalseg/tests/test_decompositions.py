"""Each TTNN-replacement decomposition must match the original torch op in fp32.

Shapes come from the real network (pinned checkpoint) at the 112x112x128 patch. Run as a script to
write eval/decomposition_errors.json with the measured max abs errors.
"""
import json
import sys

import pytest
import torch
import torch.nn.functional as F

from tt_totalseg.config import MODEL_DIR, PORT_ROOT
from tt_totalseg.reference import decompositions as dc
from tt_totalseg.reference.model import load_reference

TOL = {
    "convtranspose3d_matmul": 1e-4,
    "convtranspose3d_conv1x1": 1e-4,
    "instnorm_groupnorm": 1e-4,
    "instnorm_layernorm": 1e-4,
    "instnorm_sliced_welford": 1e-4,
    "conv3d_sliced_s1": 1e-4,
    "conv3d_sliced_s2": 1e-4,
}


@pytest.fixture(scope="module")
def net():
    if not (MODEL_DIR / "fold_0" / "checkpoint_final.pth").is_file():
        pytest.skip("task 297 weights not on disk")
    torch.manual_seed(0)
    return load_reference().network


def _activation(shape, seed, offset=0.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g) * 2.0 + offset


def measure(net) -> dict:
    torch.manual_seed(0)
    out = {}
    with torch.inference_mode():
        for i, (cin, spatial) in enumerate([(320, (7, 7, 8)), (64, (56, 56, 64))]):
            tc = net.decoder.transpconvs[0 if i == 0 else 3]
            assert tc.in_channels == cin
            x = _activation((1, cin, *spatial), seed=i)
            ref = tc(x)
            w_mm, b_mm = dc.convtranspose3d_k2s2_weight_as_matmul(tc.weight, tc.bias)
            y = dc.convtranspose3d_k2s2_ndhwc(x.permute(0, 2, 3, 4, 1), w_mm, b_mm).permute(0, 4, 1, 2, 3)
            out[f"convtranspose3d_matmul[{cin}->{tc.out_channels},{spatial}]"] = (y - ref).abs().max().item()
            y2 = dc.convtranspose3d_k2s2_via_conv1x1(x, tc.weight, tc.bias)
            out[f"convtranspose3d_conv1x1[{cin}->{tc.out_channels},{spatial}]"] = (y2 - ref).abs().max().item()

        norm = net.encoder.stages[0][0].convs[0].norm
        x = _activation((1, 32, 112, 112, 128), seed=3, offset=5.0)
        ref = norm(x)
        out["instnorm_groupnorm[1,32,112,112,128]"] = (dc.instance_norm_as_group_norm(
            x, norm.weight, norm.bias, norm.eps) - ref).abs().max().item()
        out["instnorm_layernorm[1,32,112,112,128]"] = (dc.instance_norm_as_layer_norm(
            x, norm.weight, norm.bias, norm.eps) - ref).abs().max().item()
        y = dc.instance_norm_ndhwc_sliced(x.permute(0, 2, 3, 4, 1), norm.weight, norm.bias, norm.eps, n_slices=7)
        out["instnorm_sliced_welford[1,32,112,112,128,slices=7]"] = (y.permute(0, 4, 1, 2, 3) - ref).abs().max().item()

        for name, conv, shape, stride in [
            ("conv3d_sliced_s1", net.encoder.stages[0][0].convs[1].conv, (1, 32, 112, 112, 128), 1),
            ("conv3d_sliced_s2", net.encoder.stages[1][0].convs[0].conv, (1, 32, 112, 112, 128), 2),
        ]:
            x = _activation(shape, seed=4)
            ref = conv(x)
            y = dc.conv3d_ndhwc_depth_sliced(x.permute(0, 2, 3, 4, 1), conv.weight, conv.bias, stride, n_slices=5)
            out[f"{name}[{conv.in_channels}->{conv.out_channels},{shape[2:]},slices=5]"] = (
                y.permute(0, 4, 1, 2, 3) - ref).abs().max().item()
    return out


def _tol(key):
    return TOL[key.split("[")[0]]


def test_decompositions_match_fp32(net):
    errs = measure(net)
    bad = {k: v for k, v in errs.items() if not v <= _tol(k)}
    assert not bad, f"decompositions above tolerance: {bad}"


def test_pixel_shuffle_layout_is_exact():
    """Integer-valued check that the (kd, kh, kw, c) channel order lands every value at the right voxel."""
    cin, cout = 3, 2
    w = torch.zeros(cin, cout, 2, 2, 2)
    for c in range(cout):
        for kd in range(2):
            for kh in range(2):
                for kw in range(2):
                    w[0, c, kd, kh, kw] = 1000 * c + 100 * kd + 10 * kh + kw
    x = torch.zeros(1, cin, 2, 3, 4)
    x[0, 0] = 1.0
    ref = F.conv_transpose3d(x, w, torch.zeros(cout), stride=2)
    y = dc.convtranspose3d_k2s2_via_conv1x1(x, w, torch.zeros(cout))
    assert torch.equal(y, ref)


def test_halo_window():
    assert dc.halo_input_rows(slice(0, 4), stride=1) == (0, 6)
    assert dc.halo_input_rows(slice(4, 8), stride=2) == (8, 17)


def test_single_pass_variance_negative_control():
    """E[x^2]-E[x]^2 in bf16 must visibly fail the sliced-Welford tolerance. If it passes, the test data
    is too easy to separate a correct kernel from a naive one."""
    x = _activation((1, 32, 32, 32, 32), seed=5, offset=50.0)
    gamma, beta = torch.ones(32), torch.zeros(32)
    ref = F.instance_norm(x, weight=gamma, bias=beta, eps=1e-5)
    xb = x.to(torch.bfloat16)
    mean = xb.mean(dim=(2, 3, 4), keepdim=True)
    var = (xb * xb).mean(dim=(2, 3, 4), keepdim=True) - mean * mean
    naive = ((xb - mean) * torch.rsqrt(var.clamp_min(0) + 1e-5)).float()
    assert (naive - ref).abs().max().item() > 100 * TOL["instnorm_sliced_welford"]


if __name__ == "__main__":
    torch.set_num_threads(8)
    errs = measure(load_reference().network)
    path = PORT_ROOT / "eval" / "decomposition_errors.json"
    path.write_text(json.dumps({"max_abs_err_fp32": errs, "tolerance": TOL,
                                "torch": torch.__version__}, indent=2) + "\n")
    json.dump(errs, sys.stdout, indent=2)
