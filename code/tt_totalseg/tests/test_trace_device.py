"""Traced tile forward (tt_med_common.unet.trace, vendored) == untraced, bit for bit, on the device: random-weight nets of each architecture
family at reduced shapes in both profiles and both norm paths, one live trace switching between two networks, and a
replay whose input copy is skipped (must differ: the check can fail). Run with TT_METAL_TRACE_ALLOC_TRACKING=1 so
tt-metal also fails any buffer allocated while a trace is live that survives to a replay."""
from dataclasses import replace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")
pytestmark = pytest.mark.device

from tt_totalseg.tests.test_network_device import _random_net
from tt_totalseg._vendor.tt_med_common.unet import trace
from tt_totalseg.tt.network import TtUNet
from tt_totalseg.tt.profiles import PROFILES

CASES = [("297_3d_fullres", (1, 1, 32, 32, 64), 118), ("297_2d", (1, 1, 128, 128), 118),
         ("836_resenc_small", (1, 1, 64, 64, 64), 7)]


def _net(device, name, shape, ncls, profile, fused, seed=0):
    block, net = _random_net(name, shape[1], ncls, seed)
    return TtUNet.from_block(block, net.state_dict(), device, replace(PROFILES[profile], fused_norm=fused))


def _run(net, xs, traced):
    net.traced = traced
    return [net(x) for x in xs]


@pytest.mark.parametrize("fused", [False, True], ids=["composite", "fused"])
@pytest.mark.parametrize("profile", ["accurate", "fast"])
@pytest.mark.parametrize("name,shape,ncls", CASES)
def test_traced_equals_untraced(device, name, shape, ncls, profile, fused):
    net = _net(device, name, shape, ncls, profile, fused)
    xs = [torch.randn(shape, generator=torch.Generator().manual_seed(i)) for i in range(4)]
    ref = _run(net, xs, traced=False)
    assert torch.equal(_run(net, xs[:1], traced=False)[0], ref[0]), "untraced forward is not deterministic"
    got = _run(net, xs + xs[:1], traced=True)
    assert trace.is_live(net, shape)
    for i, (g, r) in enumerate(zip(got, ref + ref[:1])):
        assert torch.equal(g, r), (name, profile, fused, i, (g - r).abs().max().item())
    assert not torch.equal(ref[0], ref[1])
    trace.release()


def test_one_live_trace_switches_between_networks(device):
    name, shape, ncls = CASES[0]
    a = _net(device, name, shape, ncls, "fast", True, seed=0)
    b = _net(device, name, shape, ncls, "fast", True, seed=1)
    xs = [torch.randn(shape, generator=torch.Generator().manual_seed(i)) for i in range(3)]
    ref_a, ref_b = _run(a, xs, False), _run(b, xs, False)
    a.traced = b.traced = True
    for i, x in enumerate(xs * 2):
        assert torch.equal(a(x), ref_a[i % 3]) and trace.is_live(a, shape)
        assert torch.equal(b(x), ref_b[i % 3]) and trace.is_live(b, shape)
    trace.release()


def test_a_replay_without_the_input_copy_returns_the_stale_tile(device, monkeypatch):
    name, shape, ncls = CASES[0]
    net = _net(device, name, shape, ncls, "fast", True)
    xs = [torch.randn(shape, generator=torch.Generator().manual_seed(i)) for i in range(2)]
    ref = _run(net, xs, False)
    net.traced = True
    assert torch.equal(net(xs[0]), ref[0])
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda *a, **k: None)
    stale = net(xs[1])
    assert torch.equal(stale, ref[0]) and not torch.equal(stale, ref[1])
    trace.release()
