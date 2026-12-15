"""TTNN building blocks for nnU-Net, channels-last [N, D, H, W, C] bf16 row-major in DRAM between ops.

Each class prepares its weights once at construction and runs one network op when called. The numeric
contract for the ops TTNN lacks is code/tt_totalseg/reference/decompositions.py:
- Conv: ttnn.experimental.conv3d. 2D nets run as 3D with D=1 and kernel 1 along D.
- Upsample (ConvTranspose with kernel == stride): 1x1x1 conv3d to prod(stride)*Cout, then a 3D pixel
  shuffle as one rank-6 permute (spec: convtranspose3d_k2s2_via_conv1x1 / pixel_shuffle3d_ndhwc;
  the same channel order (kd, kh, kw, c) as models/tt_dit/models/vae/vae_ltx.py
  `_depth_to_space_channels_last`).
- InstanceNormAct: two-pass moments over the whole volume, not the sliced Welford merge of
  instance_norm_ndhwc_sliced in reference/decompositions.py: the mean, then the mean of the squared centered
  values, each a column reduction over the D*H*W rows. Statistics and the affine run in the profile's norm_dtype
  (fp32 on accurate, bf16 on fast). Optional residual add before the LeakyReLU (ResidualEncoderUNet BasicBlockD).
  With profile.fused_norm the whole norm -> affine -> residual -> LeakyReLU tail is one generic_op
  (tt/fused_norm.py); norm_dtype is then only the L1 format of gamma, beta and the per-channel scale and shift.
  The kernel always runs HiFi4 with fp32 DEST, so the profile's norm_fidelity and fp32_dest_acc do not apply.
- AvgPool(stride) + 1x1 projection (ResEnc skip) folds into one conv3d with kernel = stride = s and
  weight W / prod(s) at every tap.
"""
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import ttnn

from tt_totalseg.tt.blocking import ALIGN, conv3d_blocking
from tt_totalseg.tt.fused_norm import fused_instance_norm
from tt_totalseg.tt.layout import ncdhw_to_ndhwc_bf16, ndhwc_to_ncdhw_fp32
from tt_totalseg.tt.profiles import Profile

Vec3 = Tuple[int, int, int]
DTYPES = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32}


def pad_to(c: int, unit: int = ALIGN) -> int:
    return -(-c // unit) * unit


def kernel_config(device, fidelity: str, fp32_dest_acc: bool):
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidelity), math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc, packer_l1_acc=False)


def out_dims(dhw: Sequence[int], kernel: Vec3, stride: Vec3, padding: Vec3) -> Vec3:
    return tuple((i + 2 * p - k) // s + 1 for i, k, s, p in zip(dhw, kernel, stride, padding))


class Conv:
    """conv3d with weight [Cout, Cin, kd, kh, kw] (torch layout). Input channels are zero-padded to a
    multiple of 32 on the weight side; the caller pads the activation the same way (to_device does)."""

    def __init__(self, device, weight: torch.Tensor, bias: Optional[torch.Tensor], stride: Vec3, padding: Vec3,
                 fidelity: str, profile: Profile):
        cout, cin = weight.shape[:2]
        self.device, self.cout, self.cin = device, cout, pad_to(cin)
        self.kernel, self.stride, self.padding = tuple(weight.shape[2:]), tuple(stride), tuple(padding)
        w = F.pad(weight.float(), (0, 0, 0, 0, 0, 0, 0, self.cin - cin))
        self._w_host = w
        self.bias = None if bias is None else ttnn.from_torch(
            bias.float().reshape(1, -1), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self.kcfg = kernel_config(device, fidelity, profile.fp32_dest_acc)
        self._prepared = {}

    def _config(self, out_dhw):
        cin_b, cout_b, t_b, h_b, w_b = conv3d_blocking(self.cin, self.cout, self.kernel, out_dhw)
        if cin_b not in self._prepared:
            self._prepared[cin_b] = ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=ttnn.from_torch(self._w_host, dtype=ttnn.bfloat16), groups=1, C_in_block=cin_b,
                alignment=ALIGN, device=self.device)
        cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT,
                                T_out_block=t_b, H_out_block=h_b, W_out_block=w_b, C_in_block=cin_b,
                                C_out_block=cout_b, compute_with_storage_grid_size=self.device.compute_with_storage_grid_size())
        return self._prepared[cin_b], cfg

    def __call__(self, x):
        n, d, h, w, c = x.shape
        assert c == self.cin, f"conv expects {self.cin} input channels, got {c}"
        weight, cfg = self._config(out_dims((d, h, w), self.kernel, self.stride, self.padding))
        return ttnn.experimental.conv3d(
            input_tensor=x, weight_tensor=weight, device=self.device, bias_tensor=self.bias, dtype=ttnn.bfloat16,
            output_channels=self.cout, kernel_size=self.kernel, stride=self.stride, padding=self.padding,
            config=cfg, compute_kernel_config=self.kcfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def same_padding(kernel: Vec3) -> Vec3:
    return tuple((k - 1) // 2 for k in kernel)


def upsample_weight_as_conv1x1(weight: torch.Tensor, bias: Optional[torch.Tensor]):
    """ConvTranspose weight [Cin, Cout, sd, sh, sw] -> conv1x1 weight [P*Cout, Cin, 1, 1, 1] with output
    channel order (kd, kh, kw, c), bias repeated P times (reference/decompositions.py)."""
    cin, cout = weight.shape[:2]
    p = weight[0, 0].numel()
    w_mm = weight.permute(0, 2, 3, 4, 1).reshape(cin, p * cout)
    b = None if bias is None else bias.repeat(p)
    return w_mm.t().reshape(p * cout, cin, 1, 1, 1).contiguous(), b


class Upsample:
    def __init__(self, device, weight: torch.Tensor, bias: Optional[torch.Tensor], profile: Profile):
        self.cout = weight.shape[1]
        self.s = tuple(weight.shape[2:])
        w1, b1 = upsample_weight_as_conv1x1(weight.float(), None if bias is None else bias.float())
        self.conv = Conv(device, w1, b1, (1, 1, 1), (0, 0, 0), profile.upsample_fidelity, profile)

    def __call__(self, x):
        n, d, h, w, _ = x.shape
        sd, sh, sw = self.s
        y = self.conv(x)
        y = ttnn.reshape(y, (n * d, h, w, sd, sh, sw * self.cout))
        y = ttnn.permute(y, (0, 3, 1, 4, 2, 5))
        return ttnn.reshape(y, (n, d * sd, h * sh, w * sw, self.cout))


class InstanceNormAct:
    """InstanceNorm (affine) over D*H*W per channel, then optional residual add, then optional LeakyReLU."""

    def __init__(self, device, gamma: torch.Tensor, beta: torch.Tensor, eps: float, negative_slope: Optional[float],
                 profile: Profile):
        self.dtype = DTYPES[profile.norm_dtype]
        c = gamma.numel()
        self.gamma = ttnn.from_torch(gamma.float().reshape(1, 1, 1, c), device=device, dtype=self.dtype, layout=ttnn.TILE_LAYOUT)
        self.beta = ttnn.from_torch(beta.float().reshape(1, 1, 1, c), device=device, dtype=self.dtype, layout=ttnn.TILE_LAYOUT)
        self.eps, self.slope = eps, negative_slope
        self.fused = profile.fused_norm
        self.kcfg = kernel_config(device, profile.norm_fidelity, profile.fp32_dest_acc)

    def _rows(self, x):
        n, d, h, w, c = x.shape
        assert n == 1, "batch 1 only"
        t = ttnn.to_layout(ttnn.reshape(x, (1, 1, d * h * w, c)), ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return t if self.dtype == ttnn.bfloat16 else ttnn.typecast(t, self.dtype)

    def _fused(self, x, residual):
        shape = tuple(x.shape)
        n, d, h, w, c = shape
        assert n == 1, "batch 1 only"

        def rows(v):
            return ttnn.to_layout(ttnn.reshape(v, (1, 1, d * h * w, c)), ttnn.TILE_LAYOUT,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
        t = rows(x)
        r = None if residual is None else rows(residual)
        y = fused_instance_norm(t, self.gamma, self.beta, self.eps, self.slope, r)
        ttnn.deallocate(t)
        if r is not None:
            ttnn.deallocate(r)
        out = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(y)
        return ttnn.reshape(out, shape)

    def __call__(self, x, residual=None):
        if self.fused:
            return self._fused(x, residual)
        shape = tuple(x.shape)
        t = self._rows(x)
        mean = ttnn.mean(t, dim=-2, keepdim=True, compute_kernel_config=self.kcfg)
        xc = ttnn.subtract(t, mean)
        var = ttnn.mean(ttnn.multiply(xc, xc), dim=-2, keepdim=True, compute_kernel_config=self.kcfg)
        ttnn.deallocate(xc)
        scale = ttnn.multiply(ttnn.rsqrt(ttnn.add(var, self.eps)), self.gamma)
        shift = ttnn.subtract(self.beta, ttnn.multiply(mean, scale))
        y = ttnn.add(ttnn.multiply(t, scale), shift)
        ttnn.deallocate(t)
        if residual is not None:
            y = ttnn.add(y, self._rows(residual))
        if self.slope is not None:
            y = ttnn.leaky_relu(y, negative_slope=self.slope)
        if self.dtype != ttnn.bfloat16:
            y = ttnn.typecast(y, ttnn.bfloat16)
        return ttnn.reshape(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG), shape)


def concat_channels(a, b):
    return ttnn.concat([a, b], dim=4, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def to_host_tensor(x_ncdhw: torch.Tensor):
    """[N, C, D, H, W] (or [N, C, H, W] for 2D nets) fp32 -> host ttnn [N, D, H, W, pad32(C)] bf16 row-major."""
    return ttnn.from_torch(ncdhw_to_ndhwc_bf16(x_ncdhw, pad_to(x_ncdhw.shape[1])), dtype=ttnn.bfloat16,
                           layout=ttnn.ROW_MAJOR_LAYOUT)


def to_device(x_ncdhw: torch.Tensor, device):
    """to_host_tensor, then into DRAM."""
    return ttnn.to_device(to_host_tensor(x_ncdhw), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def to_host(x, channels: int, ndim: int = 3) -> torch.Tensor:
    """[N, D, H, W, C'] device -> [N, channels, D, H, W] fp32 (2D nets drop D)."""
    return ndhwc_to_ncdhw_fp32(ttnn.to_torch(x), channels, ndim)
