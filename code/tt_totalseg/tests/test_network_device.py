"""Whole-network checks of TtUNet against the upstream torch module with random weights, at reduced
shapes, for every supported architecture family (3D plain, 2D plain, 3D residual encoder), in both profiles.
Gates: test_network_device.gates.json, frozen per profile from committed ttsim runs of this test."""
import json
from pathlib import Path

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from tt_totalseg.reference.model import forward_with_stages
from tt_totalseg._vendor.tt_med_common.unet.arch import build_torch
from tt_totalseg._vendor.tt_med_common.unet.compare import metrics
from tt_totalseg.tt.network import TtUNet

BLOCKS = Path(__file__).parent / "arch_blocks"
GATES = json.loads(Path(__file__).with_suffix(".gates.json").read_text())["profiles"]


def _random_net(name, cin, ncls, seed=0):
    block = json.loads((BLOCKS / f"{name}.json").read_text())
    torch.manual_seed(seed)
    net = build_torch(block, cin, ncls).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d)):
                m.weight.uniform_(0.5, 1.5)
                m.bias.normal_(0, 0.2)
    return block, net


@pytest.mark.parametrize("profile", ["accurate", "fast"])
@pytest.mark.parametrize("name,shape,ncls", [
    ("297_3d_fullres", (1, 1, 32, 32, 64), 118),   # bottleneck 2x2x4: InstanceNorm over <=4 voxels is ill-conditioned
    ("297_2d", (1, 1, 128, 128), 118),
    ("resenc_small", (1, 1, 8, 16, 16), 5),
    ("836_resenc_small", (1, 1, 64, 64, 64), 7),   # 8-feature ResEnc, widths padded to 32 on device
])
@pytest.mark.device
def test_network_matches_torch(device, name, shape, ncls, profile):
    if profile not in GATES:
        pytest.fail(f"no frozen {profile} gate in test_network_device.gates.json; freeze one from a committed run")
    g = GATES[profile]
    block, net = _random_net(name, shape[1], ncls)
    x = torch.randn(shape)
    ref = forward_with_stages(net, x)
    tt = TtUNet.from_block(block, net.state_dict(), device, profile)
    got = tt.stages(x)
    assert set(got) == set(ref) - {"input"}
    rows = {k: metrics(got[k], ref[k]) for k in got}
    for k, m in rows.items():
        print(name, profile, k, {a: round(b, 6) for a, b in m.items()})
    agree = (got["logits"].argmax(1) == ref["logits"].argmax(1)).float().mean().item()
    print(name, profile, "argmax agreement", agree)
    bad = {k: m for k, m in rows.items() if not m["pcc"] >= g["stage_pcc_min"]}
    assert not bad, bad
    assert agree >= g["argmax_agreement_min"], (name, profile, agree)
