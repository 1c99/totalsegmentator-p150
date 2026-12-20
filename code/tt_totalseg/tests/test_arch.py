"""Host-only checks of the engine contract (tt_med_common.unet.arch, vendored). No ttnn needed."""
import copy
import json
from pathlib import Path

import pytest
import torch

from tt_totalseg.reference.model import forward_with_stages
from tt_totalseg._vendor.tt_med_common.unet.arch import UnsupportedArchitecture, build_torch, io_channels, pad_channels, parse_block

BLOCKS = Path(__file__).parent / "arch_blocks"
REGISTRY = Path(__file__).resolve().parents[1] / "variants" / "registry.json"


def _block(name):
    return json.loads((BLOCKS / f"{name}.json").read_text())


def test_297_3d_spec():
    s = parse_block(_block("297_3d_fullres"))
    assert (s.network, s.ndim, s.features) == ("PlainConvUNet", 3, (32, 64, 128, 256, 320))
    assert s.strides[0] == (1, 1, 1) and s.strides[1:] == ((2, 2, 2),) * 4
    assert s.total_stride() == (16, 16, 16) and s.negative_slope == 0.01 and s.norm_eps == 1e-5


def test_2d_normalized_to_3d():
    s = parse_block(_block("297_2d"))
    assert s.ndim == 2 and s.kernels[0] == (1, 3, 3) and s.strides[1] == (1, 2, 2)


def test_resenc_spec():
    s = parse_block(_block("resenc_small"))
    assert s.network == "ResidualEncoderUNet" and s.n_per_stage == (1, 2, 2, 2) and s.kernels[0] == (1, 3, 3)


@pytest.mark.parametrize("edit,match", [
    (lambda kw: kw.update(norm_op="torch.nn.modules.batchnorm.BatchNorm3d"), "InstanceNorm"),
    (lambda kw: kw.update(nonlin="torch.nn.ReLU"), "LeakyReLU"),
    (lambda kw: kw.update(dropout_op="torch.nn.Dropout3d"), "dropout"),
    (lambda kw: kw["norm_op_kwargs"].update(affine=False), "affine"),
])
def test_rejects_unsupported(edit, match):
    b = copy.deepcopy(_block("297_3d_fullres"))
    edit(b["arch_kwargs"])
    with pytest.raises(UnsupportedArchitecture, match=match):
        parse_block(b)


@pytest.mark.parametrize("name,cin,ncls", [("297_3d_fullres", 1, 118), ("297_2d", 1, 118), ("resenc_small", 1, 5)])
def test_build_torch_roundtrip(name, cin, ncls):
    net = build_torch(_block(name), cin, ncls)
    assert io_channels(net.state_dict()) == (cin, ncls)


def registry_block(m: dict) -> dict:
    """Architecture block of a registry model entry (older registries name the import list arch_kwargs_req_import)."""
    return {"network_class_name": m["network_class_name"], "arch_kwargs": m["arch_kwargs"],
            "_kw_requires_import": m.get("_kw_requires_import", m.get("arch_kwargs_req_import"))}


def test_every_registry_model_parses():
    models = json.loads(REGISTRY.read_text())["models"]
    assert len(models) == 62
    specs = {k: parse_block(registry_block(m)) for k, m in models.items()}
    small = [k for k, s in specs.items() if s.features[0] == 8]
    assert sorted(int(k.split(":")[0]) for k in small) == [831, 832, 833, 834, 835, 836]


def _random_norm_affine(net, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d)):
                m.weight.copy_(torch.rand(m.weight.shape, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.2)
    return net


def test_pad_channels_is_exact_on_resenc_small():
    block = _block("836_resenc_small")
    torch.manual_seed(0)
    net = _random_norm_affine(build_torch(block, 1, 7).eval())
    wide = pad_channels(net)
    assert all(m.weight.shape[0] % 32 == 0 for m in wide.modules() if isinstance(m, torch.nn.InstanceNorm3d))
    x = torch.randn(1, 1, 64, 64, 64)
    ref, got = forward_with_stages(net, x), forward_with_stages(wide, x)
    for name, r in ref.items():
        c = r.shape[1]
        assert got[name].shape[1] % 32 == 0 or name in ("input", "logits"), name
        assert torch.count_nonzero(got[name][:, c:]) == 0, f"{name}: padded channels not exactly zero"
        torch.testing.assert_close(got[name][:, :c], r, rtol=1e-4, atol=1e-4 * float(r.abs().max()), msg=name)


def test_pad_channels_is_a_copy_when_aligned():
    block = _block("297_3d_fullres")
    net = build_torch(block, 1, 118)
    wide = pad_channels(net)
    a, b = net.state_dict(), wide.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_concat_layout_matters():
    """Negative control for the padding: front-packing the decoder concat as one segment puts the skip's
    real channels on zero weights. The padded net must then disagree with the original."""
    from tt_totalseg._vendor.tt_med_common.unet import arch
    block = _block("836_resenc_small")
    torch.manual_seed(0)
    net = _random_norm_affine(build_torch(block, 1, 7).eval())
    orig = arch._front_packed
    arch._front_packed = lambda real, padded, segments: orig(real, padded, 1)
    try:
        wide = pad_channels(net)
    finally:
        arch._front_packed = orig
    x = torch.randn(1, 1, 64, 64, 64)
    assert not torch.allclose(forward_with_stages(wide, x)["logits"], forward_with_stages(net, x)["logits"], atol=1e-2)
