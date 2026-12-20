"""The engine contract: an nnU-Net v2 `architecture` block plus a state_dict.

    block = {"network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
             "arch_kwargs": {...}, "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"]}

That is `plans["configurations"][cfg]["architecture"]` in new-format plans, and what
`nnunetv2.utilities.plans_handling.plans_handler.ConfigurationManager` reconstructs for old-format plans
(`network_arch_class_name`, `network_arch_init_kwargs`, `network_arch_init_kwargs_req_import`).

`parse_block` checks the block against what the TTNN engine implements and returns a `UNetSpec`, with 2D
normalized to 3D (D=1, kernel and stride 1 along D). `build_torch` builds the upstream module the same way
`nnunetv2.utilities.get_network_from_plans` does, deep supervision off. The TT network reads its weights
from that module, so state_dict key naming stays upstream's business and loading is strict.

conv3d needs input channels in multiples of 32, and the ResEnc "small" models (TotalSegmentator v3
tasks 831-836) start at 8 features. `pad_channels` widens every hidden width to a multiple of 32 with
zero weights, zero bias and zero norm affine, so the padded channels stay exactly 0 through conv,
InstanceNorm, LeakyReLU, residual adds and upsampling, and the real channels are unchanged.
"""
import copy
import pydoc
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import torch

Vec3 = Tuple[int, int, int]

SUPPORTED_NETWORKS = {
    "dynamic_network_architectures.architectures.unet.PlainConvUNet": "PlainConvUNet",
    "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet": "ResidualEncoderUNet",
}
CONV_OPS = {"torch.nn.modules.conv.Conv3d": 3, "torch.nn.modules.conv.Conv2d": 2}
NORM_OPS = {"torch.nn.modules.instancenorm.InstanceNorm3d": 3, "torch.nn.modules.instancenorm.InstanceNorm2d": 2}
NONLINS = {"torch.nn.LeakyReLU", "torch.nn.modules.activation.LeakyReLU"}
CHANNEL_ALIGN = 32


class UnsupportedArchitecture(ValueError):
    pass


@dataclass(frozen=True)
class UNetSpec:
    network: str                      # "PlainConvUNet" | "ResidualEncoderUNet"
    ndim: int                         # 2 or 3; the engine always runs 3D
    features: Tuple[int, ...]
    kernels: Tuple[Vec3, ...]
    strides: Tuple[Vec3, ...]
    n_per_stage: Tuple[int, ...]      # convs (PlainConvUNet) or residual blocks (ResidualEncoderUNet)
    n_conv_per_stage_decoder: Tuple[int, ...]
    conv_bias: bool
    norm_eps: float
    negative_slope: float
    stem_channels: Optional[int]

    @property
    def n_stages(self) -> int:
        return len(self.features)

    def total_stride(self) -> Vec3:
        out = [1, 1, 1]
        for s in self.strides:
            out = [a * b for a, b in zip(out, s)]
        return tuple(out)


def _to3(v, ndim: int, n: int):
    """Scalar, per-stage list, or per-stage list of per-axis lists -> n tuples of 3 ints."""
    if isinstance(v, int):
        v = [v] * n
    out = []
    for e in v:
        e = [e] * ndim if isinstance(e, int) else list(e)
        if len(e) != ndim:
            raise UnsupportedArchitecture(f"expected {ndim} entries per stage, got {e}")
        out.append(tuple([1] * (3 - ndim) + e))
    if len(out) != n:
        raise UnsupportedArchitecture(f"expected {n} stages, got {len(out)}")
    return tuple(out)


def _per_stage(v, n: int) -> Tuple[int, ...]:
    v = [v] * n if isinstance(v, int) else list(v)
    if len(v) != n:
        raise UnsupportedArchitecture(f"expected {n} entries, got {v}")
    return tuple(int(i) for i in v)


def parse_block(block: Mapping) -> UNetSpec:
    cls = block["network_class_name"]
    if cls not in SUPPORTED_NETWORKS:
        raise UnsupportedArchitecture(f"network {cls} not implemented; supported: {sorted(SUPPORTED_NETWORKS)}")
    kw = dict(block["arch_kwargs"])
    ndim = CONV_OPS.get(kw["conv_op"])
    if ndim is None:
        raise UnsupportedArchitecture(f"conv_op {kw['conv_op']}")
    if NORM_OPS.get(kw.get("norm_op")) != ndim:
        raise UnsupportedArchitecture(f"norm_op {kw.get('norm_op')} with conv_op {kw['conv_op']}; only InstanceNorm is implemented")
    norm_kw = kw.get("norm_op_kwargs") or {}
    if not norm_kw.get("affine", False):
        raise UnsupportedArchitecture("InstanceNorm without affine")
    if kw.get("nonlin") not in NONLINS:
        raise UnsupportedArchitecture(f"nonlin {kw.get('nonlin')}; only LeakyReLU is implemented")
    if kw.get("dropout_op") is not None:
        raise UnsupportedArchitecture("dropout_op must be None at inference")
    if kw.get("nonlin_first", False):
        raise UnsupportedArchitecture("nonlin_first=True")
    if kw.get("deep_supervision", False):
        raise UnsupportedArchitecture("deep_supervision must be off")
    network = SUPPORTED_NETWORKS[cls]
    n = int(kw["n_stages"])
    features = _per_stage(kw["features_per_stage"], n)
    if network == "ResidualEncoderUNet":
        n_per_stage = _per_stage(kw["n_blocks_per_stage"], n)
        block_cls = kw.get("block", "BasicBlockD")
        if "BasicBlockD" not in str(block_cls):
            raise UnsupportedArchitecture(f"residual block {block_cls}; only BasicBlockD is implemented")
        for k in ("bottleneck_channels", "stochastic_depth_p", "squeeze_excitation"):
            if kw.get(k):
                raise UnsupportedArchitecture(f"{k}={kw[k]}")
        stem = kw.get("stem_channels")
    else:
        n_per_stage = _per_stage(kw["n_conv_per_stage"], n)
        stem = None
    kernels = _to3(kw["kernel_sizes"], ndim, n)
    if any(k % 2 == 0 for kk in kernels for k in kk):
        raise UnsupportedArchitecture(f"even conv kernel in {kernels}")
    slope = float((kw.get("nonlin_kwargs") or {}).get("negative_slope", 0.01))
    return UNetSpec(network=network, ndim=ndim, features=features, kernels=kernels,
                    strides=_to3(kw["strides"], ndim, n), n_per_stage=n_per_stage,
                    n_conv_per_stage_decoder=_per_stage(kw["n_conv_per_stage_decoder"], n - 1),
                    conv_bias=bool(kw.get("conv_bias", False)), norm_eps=float(norm_kw.get("eps", 1e-5)),
                    negative_slope=slope, stem_channels=stem)


def io_channels(state_dict: Mapping[str, torch.Tensor]) -> Tuple[int, int]:
    """(input_channels, num_classes) read off the weights: the first encoder conv and the last seg layer."""
    first = next(v for k, v in state_dict.items() if k.startswith("encoder.") and k.endswith("conv.weight"))
    seg = sorted((k for k in state_dict if k.startswith("decoder.seg_layers.") and k.endswith(".weight")),
                 key=lambda k: int(k.split(".")[2]))
    return int(first.shape[1]), int(state_dict[seg[-1]].shape[0])


def build_torch(block: Mapping, input_channels: int, num_classes: int) -> torch.nn.Module:
    """Same construction as nnunetv2.utilities.get_network_from_plans (deep supervision off)."""
    kw = dict(block["arch_kwargs"])
    for k in block.get("_kw_requires_import", ()):
        if kw.get(k) is not None:
            kw[k] = pydoc.locate(kw[k])
    cls = pydoc.locate(block["network_class_name"])
    if cls is None:
        raise UnsupportedArchitecture(f"cannot import {block['network_class_name']}")
    return cls(input_channels=input_channels, num_classes=num_classes, deep_supervision=False, **kw)


def load_torch(block: Mapping, state_dict: Mapping[str, torch.Tensor]) -> torch.nn.Module:
    cin, ncls = io_channels(state_dict)
    net = build_torch(block, cin, ncls)
    net.load_state_dict(state_dict, strict=True)
    return net.float().eval()


def _align(c: int) -> int:
    return -(-int(c) // CHANNEL_ALIGN) * CHANNEL_ALIGN


def _front_packed(real: int, padded: int, segments: int) -> torch.Tensor:
    """Indices of the real channels in a padded dim made of `segments` equal parts, each front-packed."""
    c, cp = real // segments, padded // segments
    return torch.tensor([g * cp + j for g in range(segments) for j in range(c)])


def _pad_dim(p: torch.nn.Parameter, dim: int, segments: int = 1) -> torch.nn.Parameter:
    real = p.shape[dim]
    padded = segments * _align(real // segments)
    if padded == real:
        return p
    z = torch.zeros(p.shape[:dim] + (padded,) + p.shape[dim + 1:], dtype=p.dtype)
    return torch.nn.Parameter(z.index_copy_(dim, _front_packed(real, padded, segments), p.detach()), requires_grad=False)


CONVS = (torch.nn.Conv2d, torch.nn.Conv3d)
TRANSPOSED = (torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)
NORMS = (torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d)


def pad_channels(net: torch.nn.Module) -> torch.nn.Module:
    """A copy of `net` whose hidden widths are multiples of CHANNEL_ALIGN, same module graph (a BasicBlockD
    keeps its projection even when the padded widths match). Real channels sit at the front of each tensor;
    a decoder stage's first conv reads the concat [up, skip] as two front-packed halves. The network input
    and the seg heads keep their widths. For an aligned net this is an exact copy."""
    from dynamic_network_architectures.building_blocks.residual import BasicBlockD
    wide = copy.deepcopy(net).float().eval()
    first = next(m for m in wide.encoder.modules() if isinstance(m, CONVS))
    heads = set(wide.decoder.seg_layers)
    concat = {st.convs[0].conv for st in wide.decoder.stages}
    with torch.no_grad():
        for m in wide.modules():
            if isinstance(m, CONVS + TRANSPOSED):
                out_dim, in_dim = (1, 0) if isinstance(m, TRANSPOSED) else (0, 1)
                if m not in heads:
                    m.weight = _pad_dim(m.weight, out_dim)
                    if m.bias is not None:
                        m.bias = _pad_dim(m.bias, 0)
                if m is not first:
                    m.weight = _pad_dim(m.weight, in_dim, 2 if m in concat else 1)
                m.out_channels, m.in_channels = m.weight.shape[out_dim], m.weight.shape[in_dim]
            elif isinstance(m, NORMS):
                m.weight, m.bias = _pad_dim(m.weight, 0), _pad_dim(m.bias, 0)
                m.num_features = m.weight.shape[0]
            elif isinstance(m, BasicBlockD):
                m.input_channels, m.output_channels = _align(m.input_channels), _align(m.output_channels)
    return wide
