"""Op-level checks of the engine's ops (tt_med_common.unet.ops, vendored) against torch on ttsim (or hardware). Random weights and inputs at small
shapes that hit every code path the 3D/2D nnU-Net engine uses."""
import pytest
import torch
import torch.nn.functional as F

ttnn = pytest.importorskip("ttnn")

from tt_totalseg._vendor.tt_med_common.unet import ops
from tt_totalseg._vendor.tt_med_common.unet.compare import metrics
from tt_totalseg.tt.profiles import PROFILES

PCC_MIN = 0.999
NRMSE_MAX = 0.02


def _check(got, ref, pcc_min=PCC_MIN, nrmse_max=NRMSE_MAX):
    m = metrics(got, ref)
    print(m)
    assert m["pcc"] >= pcc_min and m["nrmse"] <= nrmse_max, m
    return m


@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("cin,cout,dhw,k,s", [
    (1, 32, (8, 8, 16), (3, 3, 3), (1, 1, 1)),       # stem: Cin 1 padded to 32
    (32, 64, (8, 8, 16), (3, 3, 3), (2, 2, 2)),      # strided downsampling conv
    (64, 32, (4, 8, 8), (3, 3, 3), (1, 1, 1)),       # decoder conv after concat
    (256, 320, (4, 4, 4), (3, 3, 3), (1, 1, 1)),     # C_out 320 needs C_out_block 64
    (32, 32, (1, 16, 16), (1, 3, 3), (1, 1, 1)),     # 2D conv as 3D
    (32, 64, (4, 8, 8), (1, 3, 3), (1, 2, 2)),       # anisotropic stride
    (32, 118, (4, 4, 8), (1, 1, 1), (1, 1, 1)),      # seg head
])
@pytest.mark.device
def test_conv(device, profile, cin, cout, dhw, k, s):
    torch.manual_seed(0)
    x = torch.randn(1, cin, *dhw)
    w = torch.randn(cout, cin, *k) / (cin * k[0] * k[1] * k[2]) ** 0.5
    b = torch.randn(cout) * 0.1
    pad = ops.same_padding(k)
    ref = F.conv3d(x.bfloat16().float(), w, b, stride=s, padding=pad)
    p = PROFILES[profile]
    conv = ops.Conv(device, w, b, s, pad, p.head_fidelity if k == (1, 1, 1) else p.conv_fidelity, p)
    _check(ops.to_host(conv(ops.to_device(x, device)), cout), ref)


@pytest.mark.parametrize("cin,cout,dhw,s", [(64, 32, (4, 4, 8), (2, 2, 2)), (320, 256, (2, 2, 2), (2, 2, 2)),
                                           (64, 32, (2, 4, 4), (1, 2, 2))])
@pytest.mark.device
def test_upsample(device, cin, cout, dhw, s):
    torch.manual_seed(1)
    x = torch.randn(1, cin, *dhw)
    tc = torch.nn.ConvTranspose3d(cin, cout, s, s)
    ref = tc(x.bfloat16().float()).detach()
    up = ops.Upsample(device, tc.weight.detach(), tc.bias.detach(), PROFILES["accurate"])
    _check(ops.to_host(up(ops.to_device(x, device)), cout), ref)


@pytest.mark.device
def test_upsample_layout_is_exact(device):
    """Integer-valued input and one-hot weights: the pixel shuffle must place every value exactly."""
    cin, cout, s = 32, 32, (2, 2, 2)
    x = torch.arange(1 * cin * 2 * 2 * 4, dtype=torch.float32).reshape(1, cin, 2, 2, 4) % 16  # x * 8 <= 120, exact in bf16
    w = torch.zeros(cin, cout, *s)
    for kd in range(2):
        for kh in range(2):
            for kw in range(2):
                w[:, :, kd, kh, kw] = torch.eye(cin) * (1 + kd * 4 + kh * 2 + kw)
    ref = F.conv_transpose3d(x, w, stride=s)
    up = ops.Upsample(device, w, None, PROFILES["accurate"])
    got = ops.to_host(up(ops.to_device(x, device)), cout)
    assert torch.equal(got, ref), (got - ref).abs().max()


@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("c,dhw,residual,act", [(32, (8, 16, 16), False, True), (320, (7, 7, 8), False, True),
                                                (64, (4, 8, 8), True, True), (32, (1, 16, 16), False, False)])
@pytest.mark.device
def test_instance_norm_act(device, profile, c, dhw, residual, act):
    torch.manual_seed(2)
    x = (torch.randn(1, c, *dhw) * 3 + torch.linspace(-4, 6, c).view(1, c, 1, 1, 1)).bfloat16().float()
    r = torch.randn(1, c, *dhw).bfloat16().float()
    g, b = torch.rand(c) + 0.5, torch.randn(c)
    ref = F.instance_norm(x, weight=g, bias=b, eps=1e-5)
    if residual:
        ref = ref + r
    if act:
        ref = F.leaky_relu(ref, 0.01)
    norm = ops.InstanceNormAct(device, g, b, 1e-5, 0.01 if act else None, PROFILES[profile])
    got = norm(ops.to_device(x, device), ops.to_device(r, device) if residual else None)
    _check(ops.to_host(got, c), ref)


@pytest.mark.device
def test_concat(device):
    a, b = torch.randn(1, 32, 4, 4, 8), torch.randn(1, 32, 4, 4, 8)
    got = ops.to_host(ops.concat_channels(ops.to_device(a, device), ops.to_device(b, device)), 64)
    assert torch.equal(got, torch.cat([a, b], 1).bfloat16().float())


@pytest.mark.device
def test_avgpool_projection_as_conv(device):
    """ResEnc skip: AvgPool(s) then 1x1 conv == one conv3d with kernel = stride = s and weight W/prod(s)."""
    torch.manual_seed(3)
    x = torch.randn(1, 32, 8, 8, 16)
    w1 = torch.randn(64, 32, 1, 1, 1) / 32 ** 0.5
    ref = F.conv3d(F.avg_pool3d(x.bfloat16().float(), 2, 2), w1)
    wk = (w1 / 8).expand(64, 32, 2, 2, 2).contiguous()
    conv = ops.Conv(device, wk, None, (2, 2, 2), (0, 0, 0), "HiFi4", PROFILES["accurate"])
    _check(ops.to_host(conv(ops.to_device(x, device)), 64), ref)


@pytest.mark.parametrize("shape", [(1, 1, 16, 16, 24), (1, 3, 40, 40)])
def test_tile_upload_rounds_like_ttnn_from_fp32(shape):
    """to_host_tensor rounds fp32 to bf16 in torch; the bits must equal ttnn.from_torch's own fp32 -> bf16 rounding."""
    x = torch.randn(shape) * 300
    x.view(-1)[:4] = torch.tensor([0x3F808000, 0x3F818000, 0xBF808000, 0x7F7FFFFF], dtype=torch.int64).to(
        torch.int32).view(torch.float32)
    y = (x.unsqueeze(2) if x.ndim == 4 else x).permute(0, 2, 3, 4, 1)
    old = ttnn.from_torch(F.pad(y, (0, 32 - shape[1])).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    got = ttnn.to_torch(ops.to_host_tensor(x))
    assert torch.equal(got.view(torch.int16), ttnn.to_torch(old).view(torch.int16))
