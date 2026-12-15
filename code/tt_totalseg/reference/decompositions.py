"""Pure-PyTorch prototypes of the ops TTNN lacks for this network, written in the shapes and layouts
the TTNN kernels will use (channels-last NDHWC, depth slicing, matmul-instead-of-conv).

Each function is a spec: tests/test_decompositions.py proves it matches the original torch op in
fp32 and records the max abs error. A TTNN implementation is correct when it matches these.
"""
from typing import Iterator, Tuple

import torch
import torch.nn.functional as F

def convtranspose3d_k2s2_weight_as_matmul(weight: torch.Tensor, bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """ConvTranspose3d weight [Cin, Cout, 2, 2, 2] -> matmul weight [Cin, 8*Cout] ordered (kd, kh, kw, cout),
    bias [8*Cout]. Done once on host at load time."""
    cin, cout, kd, kh, kw = weight.shape
    assert (kd, kh, kw) == (2, 2, 2)
    w = weight.permute(0, 2, 3, 4, 1).reshape(cin, 8 * cout)
    return w.contiguous(), bias.repeat(8).contiguous()

def pixel_shuffle3d_ndhwc(y: torch.Tensor, cout: int) -> torch.Tensor:
    """[N, D, H, W, 8*Cout] with channel order (kd, kh, kw, c) -> [N, 2D, 2H, 2W, Cout]."""
    n, d, h, w, _ = y.shape
    y = y.reshape(n, d, h, w, 2, 2, 2, cout)
    y = y.permute(0, 1, 4, 2, 5, 3, 6, 7)
    return y.reshape(n, 2 * d, 2 * h, 2 * w, cout)

def convtranspose3d_k2s2_ndhwc(x: torch.Tensor, w_mm: torch.Tensor, b_mm: torch.Tensor) -> torch.Tensor:
    """x [N, D, H, W, Cin] -> [N, 2D, 2H, 2W, Cout]. A k=2 s=2 transposed conv has no overlapping taps,
    so it is exactly one matmul (== a 1x1x1 conv3d to 8*Cout channels) plus a 3D pixel shuffle."""
    n, d, h, w, cin = x.shape
    y = (x.reshape(-1, cin) @ w_mm + b_mm).reshape(n, d, h, w, -1)
    return pixel_shuffle3d_ndhwc(y, w_mm.shape[1] // 8)

def convtranspose3d_k2s2_via_conv1x1(x_ncdhw: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Same decomposition expressed with conv3d(kernel=1) for kernels that only accept conv3d."""
    w_mm, b_mm = convtranspose3d_k2s2_weight_as_matmul(weight, bias)
    w_conv = w_mm.t().reshape(-1, weight.shape[0], 1, 1, 1)
    y = F.conv3d(x_ncdhw, w_conv, b_mm)
    y = y.permute(0, 2, 3, 4, 1)
    return pixel_shuffle3d_ndhwc(y, weight.shape[1]).permute(0, 4, 1, 2, 3)

def instance_norm_as_group_norm(x_ncdhw: torch.Tensor, gamma, beta, eps=1e-5) -> torch.Tensor:
    """Option A: ttnn.group_norm with num_groups == C (group size 1). Mathematically identical."""
    return F.group_norm(x_ncdhw, x_ncdhw.shape[1], gamma, beta, eps)

def instance_norm_as_layer_norm(x_ncdhw: torch.Tensor, gamma, beta, eps=1e-5) -> torch.Tensor:
    """Option B: reshape to [N*C, DHW], layer_norm over the last dim, then per-channel affine.
    Needs a transpose from NDHWC on device, which is why option C is preferred."""
    n, c = x_ncdhw.shape[:2]
    y = F.layer_norm(x_ncdhw.reshape(n * c, -1), (x_ncdhw[0, 0].numel(),), eps=eps).reshape_as(x_ncdhw)
    return y * gamma.view(1, c, 1, 1, 1) + beta.view(1, c, 1, 1, 1)

def depth_slices(d: int, n_slices: int) -> Iterator[slice]:
    step = -(-d // n_slices)
    for s in range(0, d, step):
        yield slice(s, min(s + step, d))

def instance_norm_ndhwc_sliced(x: torch.Tensor, gamma, beta, eps=1e-5, n_slices: int = 4,
                               stat_dtype=torch.float32) -> torch.Tensor:
    """Option C (recommended): channels-last, statistics are a column reduction over the DHW rows.
    Pass 1 streams depth slices from DRAM and merges per-slice (count, mean, M2) with Chan's parallel
    Welford update. Pass 2 streams the slices again and applies (x - mean) * rstd * gamma + beta.
    x: [N, D, H, W, C]. Statistics in stat_dtype regardless of activation dtype."""
    n, d, h, w, c = x.shape
    count = torch.zeros(n, 1, c, dtype=stat_dtype)
    mean = torch.zeros(n, 1, c, dtype=stat_dtype)
    m2 = torch.zeros(n, 1, c, dtype=stat_dtype)
    for sl in depth_slices(d, n_slices):
        xs = x[:, sl].reshape(n, -1, c).to(stat_dtype)
        cb = torch.full_like(count, xs.shape[1])
        mb = xs.mean(dim=1, keepdim=True)
        m2b = ((xs - mb) ** 2).sum(dim=1, keepdim=True)
        delta = mb - mean
        tot = count + cb
        mean = mean + delta * cb / tot
        m2 = m2 + m2b + delta ** 2 * count * cb / tot
        count = tot
    rstd = torch.rsqrt(m2 / count + eps)
    scale = (rstd * gamma.to(stat_dtype)).view(n, 1, 1, 1, c)
    shift = (beta.to(stat_dtype) - mean.view(n, c) * rstd.view(n, c) * gamma.to(stat_dtype)).view(n, 1, 1, 1, c)
    out = torch.empty_like(x)
    for sl in depth_slices(d, n_slices):
        out[:, sl] = (x[:, sl].to(stat_dtype) * scale + shift).to(x.dtype)
    return out

def conv3d_ndhwc_depth_sliced(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, stride: int,
                              n_slices: int) -> torch.Tensor:
    """x [N, D, H, W, Cin], weight [Cout, Cin, 3, 3, 3] -> [N, Do, Ho, Wo, Cout].
    The output depth range is split into n_slices. Each slice reads only its input depth window
    (with a 1-voxel halo, zero padded at the volume edges), so only one slice plus halo needs to be
    resident in L1. H/W padding stays inside the kernel (ttnn conv3d padding=[0,1,1] after a manual
    D pad, as in models/demos/unet_3d/ttnn_impl/conv3d.py)."""
    n, d, h, w, cin = x.shape
    k, p = 3, 1
    d_out = (d + 2 * p - k) // stride + 1
    xp = F.pad(x, (0, 0, 0, 0, 0, 0, p, p))  # pad D only, NDHWC
    outs = []
    for sl in depth_slices(d_out, n_slices):
        lo = sl.start * stride
        hi = (sl.stop - 1) * stride + k
        xs = xp[:, lo:hi].permute(0, 4, 1, 2, 3)
        ys = F.conv3d(xs, weight, bias, stride=stride, padding=(0, p, p))
        outs.append(ys.permute(0, 2, 3, 4, 1))
    return torch.cat(outs, dim=1)

def halo_input_rows(d_out_slice: slice, stride: int, k: int = 3) -> Tuple[int, int]:
    """Padded-input depth window [lo, hi) read by an output depth slice. The halo is k - stride rows."""
    return d_out_slice.start * stride, (d_out_slice.stop - 1) * stride + k
