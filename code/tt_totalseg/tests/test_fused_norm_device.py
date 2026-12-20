"""The fused InstanceNorm generic_op (tt_med_common/fused_norm.py + kernels/norm_*.cpp, vendored) against torch fp32 on ttsim.

Gate (frozen at first green): finite, PCC >= 0.9999, NRMSE <= 0.005, max abs error <= max|ref| / 128 (two bf16
half-ulps of the largest output). Negative controls run the same gate on a wrong eps and on a kernel built with the
mean subtraction removed; both must fail it. Set FUSED_NORM_EVIDENCE=<path.jsonl> to append one row per case."""
import json
import os
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

ttnn = pytest.importorskip("ttnn")

from tt_totalseg._vendor.tt_med_common.unet import ops
from tt_totalseg._vendor.tt_med_common.unet.compare import metrics
from tt_totalseg._vendor.tt_med_common.fused_norm import fused_instance_norm, split_rows
from tt_totalseg.tt.profiles import PROFILES

pytestmark = pytest.mark.device

GATE = {"pcc_min": 0.9999, "nrmse_max": 0.005, "max_abs_frac": 1 / 128}


def passes_gate(got, ref):
    m = metrics(got, ref)
    m["finite"] = bool(torch.isfinite(got).all())
    m["pass"] = (m["finite"] and m["pcc"] >= GATE["pcc_min"] and m["nrmse"] <= GATE["nrmse_max"]
                 and m["max_abs_err"] <= GATE["max_abs_frac"] * m["ref_max_abs"])
    return m


def _record(case, m):
    path = os.environ.get("FUSED_NORM_EVIDENCE")
    print(case, m)
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"case": case, **m}) + "\n")


def _inputs(c, dhw, seed=2, std=3.0):
    torch.manual_seed(seed)
    x = (torch.randn(1, c, *dhw) * std + torch.linspace(-4, 6, c).view(1, c, 1, 1, 1)).bfloat16().float()
    r = torch.randn(1, c, *dhw).bfloat16().float()
    return x, r, torch.rand(c) + 0.5, torch.randn(c)


def _reference(x, r, g, b, eps, residual, act):
    y = F.instance_norm(x, weight=g, bias=b, eps=eps)
    y = y + r if residual else y
    return F.leaky_relu(y, 0.01) if act else y


def _rows(t, device):
    c = t.shape[1]
    return ttnn.from_torch(t.permute(0, 2, 3, 4, 1).reshape(1, 1, -1, c).contiguous(), device=device,
                           dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def _run(device, profile, x, r, g, b, eps, residual, act, defines=(), max_parts=None):
    c = x.shape[1]
    dt = ops.DTYPES[PROFILES[profile].norm_dtype]
    gt = ttnn.from_torch(g.reshape(1, 1, 1, c), device=device, dtype=dt, layout=ttnn.TILE_LAYOUT)
    bt = ttnn.from_torch(b.reshape(1, 1, 1, c), device=device, dtype=dt, layout=ttnn.TILE_LAYOUT)
    y = fused_instance_norm(_rows(x, device), gt, bt, eps, 0.01 if act else None,
                            _rows(r, device) if residual else None, defines=defines, max_parts=max_parts)
    d, h, w = x.shape[2:]
    return ttnn.to_torch(y).float()[0, 0, :, :c].reshape(1, d, h, w, c).permute(0, 4, 1, 2, 3)


CASES = [
    (32, (2, 8, 16), False, True),    # R = 256, one column
    (64, (7, 7, 8), False, True),     # R = 392: last row tile holds 8 valid rows; two columns
    (64, (4, 8, 8), True, True),      # residual add before the LeakyReLU (ResEnc BasicBlockD)
    (32, (1, 16, 16), False, False),  # no activation (ResEnc conv2 before the residual)
    (320, (2, 4, 4), False, True),    # R = 32, ten columns over ten cores
    (32, (3, 5, 7), False, True),     # R = 105 < 4 tiles, 9 valid rows in the last
    (32, (8, 16, 32), False, True),   # R = 4096: 128 tile rows, 16 parts of 8 when row-split
]


@pytest.mark.parametrize("max_parts", [1, None], ids=["one_core_per_column", "row_split"])
@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("c,dhw,residual,act", CASES)
def test_fused_norm_matches_torch(device, profile, c, dhw, residual, act, max_parts):
    x, r, g, b = _inputs(c, dhw)
    ref = _reference(x, r, g, b, 1e-5, residual, act)
    m = passes_gate(_run(device, profile, x, r, g, b, 1e-5, residual, act, max_parts=max_parts), ref)
    rt = -(-x[0, 0].numel() // 32)
    m["parts_per_column"] = len(split_rows(rt, -(-c // 32), _cores(device), max_parts))
    _record({"test": "fused", "profile": profile, "c": c, "dhw": dhw, "residual": residual, "act": act,
             "max_parts": max_parts}, m)
    assert m["pass"], m


def _cores(device):
    g = device.compute_with_storage_grid_size()
    return g.x * g.y


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_negative_control_wrong_eps_fails_gate(device, profile):
    x, r, g, b = _inputs(32, (2, 8, 16), std=0.1)
    ref = _reference(x, r, g, b, 1e-5, False, True)
    m = passes_gate(_run(device, profile, x, r, g, b, 1e-1, False, True), ref)
    _record({"test": "negative_wrong_eps", "profile": profile}, m)
    assert m["finite"], m  # fail on the numbers, not on a NaN/Inf
    assert not m["pass"], m


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_negative_control_skipped_mean_fails_gate(device, profile):
    x, r, g, b = _inputs(64, (7, 7, 8))
    ref = _reference(x, r, g, b, 1e-5, False, True)
    m = passes_gate(_run(device, profile, x, r, g, b, 1e-5, False, True, defines=[("FUSED_NORM_SKIP_MEAN", "1")]), ref)
    _record({"test": "negative_skip_mean", "profile": profile}, m)
    assert m["finite"], m
    assert not m["pass"], m


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_composite_same_gate_for_comparison(device, profile):
    """The composite InstanceNormAct on the R = 392 case under the same op gate: it fails on fast (bf16 elementwise
    steps) and passes on accurate. Pins the card's "composite fails" claim; not a gate on the shipped default."""
    x, r, g, b = _inputs(64, (7, 7, 8))
    ref = _reference(x, r, g, b, 1e-5, False, True)
    norm = ops.InstanceNormAct(device, g, b, 1e-5, 0.01, replace(PROFILES[profile], fused_norm=False))
    m = passes_gate(ops.to_host(norm(ops.to_device(x, device)), 64), ref)
    _record({"test": "composite", "profile": profile, "c": 64, "dhw": (7, 7, 8)}, m)
    assert m["finite"], m
    assert m["pass"] == (profile == "accurate"), m


@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("c,dhw,residual,act", [(32, (8, 16, 16), False, True), (320, (7, 7, 8), False, True),
                                                (64, (4, 8, 8), True, True), (32, (1, 16, 16), False, False)])
def test_instance_norm_act_with_fused_flag(device, profile, c, dhw, residual, act):
    """InstanceNormAct behind profile.fused_norm, row-major NDHWC in and out, on the op test's shapes."""
    x, r, g, b = _inputs(c, dhw)
    ref = _reference(x, r, g, b, 1e-5, residual, act)
    norm = ops.InstanceNormAct(device, g, b, 1e-5, 0.01 if act else None, replace(PROFILES[profile], fused_norm=True))
    got = norm(ops.to_device(x, device), ops.to_device(r, device) if residual else None)
    m = passes_gate(ops.to_host(got, c), ref)
    _record({"test": "InstanceNormAct_fused_flag", "profile": profile, "c": c, "dhw": dhw, "residual": residual,
             "act": act}, m)
    assert m["pass"], m


@pytest.mark.parametrize("max_parts", [1, None], ids=["one_core_per_column", "row_split"])
@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_row_split_merge_is_load_bearing(device, profile, max_parts):
    """A depth ramp makes the per-part means differ, so the merged variance needs the between-part term. Dropping
    it (FUSED_NORM_SKIP_BETWEEN) must fail the gate when the column is split and change nothing on one core."""
    x, r, g, b = _inputs(32, (8, 16, 32), std=1.0)
    x = (x + torch.linspace(-6, 6, 8).view(1, 1, 8, 1, 1)).bfloat16().float()
    ref = _reference(x, r, g, b, 1e-5, False, True)
    good = passes_gate(_run(device, profile, x, r, g, b, 1e-5, False, True, max_parts=max_parts), ref)
    bad = passes_gate(_run(device, profile, x, r, g, b, 1e-5, False, True, defines=[("FUSED_NORM_SKIP_BETWEEN", "1")],
                           max_parts=max_parts), ref)
    _record({"test": "row_split_merge", "profile": profile, "max_parts": max_parts}, good)
    _record({"test": "negative_skip_between", "profile": profile, "max_parts": max_parts}, bad)
    assert good["pass"], good
    assert bad["finite"], bad
    assert bad["pass"] == (max_parts == 1), bad
