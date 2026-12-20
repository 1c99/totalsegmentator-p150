"""Plans-driven nnU-Net on TTNN: `TtUNet.from_block(block, state_dict, device, profile)`.

Supports PlainConvUNet and ResidualEncoderUNet (BasicBlockD), 3D and 2D, InstanceNorm(affine) +
LeakyReLU, deep supervision off. The weights are read from the upstream torch module that
`arch.load_torch` builds and loads strictly, so the engine never parses state_dict key strings.

Stage names match the ports' reference/model.py `stage_names`: enc{i}, dec{i}.up, dec{i}, logits,
plus `stem` for a ResidualEncoderUNet. Hidden widths run padded to multiples of 32 (`arch.pad_channels`);
`stages` and `__call__` read back the real channels only.
"""
import time
from typing import Dict, List, Mapping, Optional

import torch
import ttnn
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, StackedResidualBlocks
from dynamic_network_architectures.building_blocks.simple_conv_blocks import ConvDropoutNormReLU, StackedConvBlocks
from torch import nn

from . import ops, trace
from .arch import UnsupportedArchitecture, UNetSpec, load_torch, pad_channels, parse_block
from .profiles import Profile, get_profile


def _w3(w: torch.Tensor) -> torch.Tensor:
    """2D conv / transposed-conv weight -> 3D with a unit D kernel."""
    return w.detach().float() if w.ndim == 5 else w.detach().float().unsqueeze(2)


def _v3(v) -> tuple:
    v = [v] if isinstance(v, int) else list(v)
    return tuple([1] * (3 - len(v)) + v) if len(v) < 3 else tuple(v)


class ConvNormAct:
    def __init__(self, device, m: ConvDropoutNormReLU, profile: Profile, slope: Optional[float] = "module"):
        w = _w3(m.conv.weight)
        k = tuple(w.shape[2:])
        self.conv = ops.Conv(device, w, m.conv.bias, _v3(m.stride), ops.same_padding(k), profile.conv_fidelity, profile)
        if slope == "module":
            slope = m.nonlin.negative_slope if hasattr(m, "nonlin") else None
        self.norm = ops.InstanceNormAct(device, m.norm.weight.detach(), m.norm.bias.detach(), m.norm.eps, slope, profile)

    def __call__(self, x, residual=None):
        y = self.conv(x)
        out = self.norm(y, residual)
        ttnn.deallocate(y)
        return out


class Skip:
    """BasicBlockD skip: [AvgPool(s)] then [1x1 conv + norm], as one strided conv3d plus norm."""

    def __init__(self, device, skip: nn.Sequential, cin: int, profile: Profile):
        pool = next((m for m in skip if isinstance(m, (nn.AvgPool2d, nn.AvgPool3d))), None)
        proj = next((m for m in skip if isinstance(m, ConvDropoutNormReLU)), None)
        s = _v3(pool.kernel_size) if pool is not None else (1, 1, 1)
        if pool is not None and _v3(pool.stride) != s:
            raise UnsupportedArchitecture("skip pool with kernel != stride")
        w = _w3(proj.conv.weight) if proj is not None else torch.eye(cin).reshape(cin, cin, 1, 1, 1)
        n_taps = s[0] * s[1] * s[2]
        w = (w / n_taps).expand(w.shape[0], w.shape[1], *s).contiguous()
        bias = proj.conv.bias if proj is not None else None
        self.conv = ops.Conv(device, w, bias, s, (0, 0, 0), profile.conv_fidelity, profile)
        self.norm = None if proj is None else ops.InstanceNormAct(
            device, proj.norm.weight.detach(), proj.norm.bias.detach(), proj.norm.eps, None, profile)

    def __call__(self, x):
        y = self.conv(x)
        if self.norm is None:
            return y
        out = self.norm(y)
        ttnn.deallocate(y)
        return out


class ResBlock:
    def __init__(self, device, m: BasicBlockD, profile: Profile):
        self.conv1 = ConvNormAct(device, m.conv1, profile)
        self.conv2 = ConvNormAct(device, m.conv2, profile, slope=m.nonlin2.negative_slope if isinstance(m.nonlin2, nn.LeakyReLU) else None)
        self.skip = Skip(device, m.skip, m.input_channels, profile) if isinstance(m.skip, nn.Sequential) else None

    def __call__(self, x):
        residual = x if self.skip is None else self.skip(x)
        out = self.conv2(self.conv1(x), residual=residual)
        if self.skip is not None:
            ttnn.deallocate(residual)
        return out


def _encoder_blocks(device, stage: nn.Module, profile: Profile) -> List:
    if isinstance(stage, StackedConvBlocks):
        return [ConvNormAct(device, c, profile) for c in stage.convs]
    if isinstance(stage, StackedResidualBlocks):
        return [ResBlock(device, b, profile) for b in stage.blocks]
    if isinstance(stage, nn.Sequential):
        return [b for child in stage for b in _encoder_blocks(device, child, profile)]
    raise UnsupportedArchitecture(f"encoder stage module {type(stage).__name__} (pool_type != 'conv'?)")


class TtUNet:
    """A port subclasses this to name its environment switches: TRACE_ENV (trace.enabled) and FUSED_NORM_ENV
    (profiles.get_profile); None leaves tracing off and the profile as given."""
    TRACE_ENV: Optional[str] = None
    FUSED_NORM_ENV: Optional[str] = None

    def __init__(self, spec: UNetSpec, torch_net: nn.Module, device, profile: Profile):
        trace.release()
        self.spec, self.device, self.profile = spec, device, profile
        self.traced = trace.enabled(self.TRACE_ENV)
        self._compiled = set()
        torch_net = pad_channels(torch_net)
        enc = torch_net.encoder
        self.stem = _encoder_blocks(device, enc.stem, profile) if getattr(enc, "stem", None) is not None else []
        self.enc = [_encoder_blocks(device, st, profile) for st in enc.stages]
        dec = torch_net.decoder
        self.up = [ops.Upsample(device, _w3(t.weight), t.bias.detach() if t.bias is not None else None, profile)
                   for t in dec.transpconvs]
        self.dec = [[ConvNormAct(device, c, profile) for c in st.convs] for st in dec.stages]
        head = dec.seg_layers[-1]
        self.num_classes = head.out_channels
        self.head = ops.Conv(device, _w3(head.weight), head.bias, (1, 1, 1), (0, 0, 0), profile.head_fidelity, profile)
        self.channels = {f"enc{i}": c for i, c in enumerate(spec.features)}
        if self.stem:
            self.channels["stem"] = spec.stem_channels or spec.features[0]
        for i in range(len(self.dec)):
            self.channels[f"dec{i}.up"] = self.channels[f"dec{i}"] = spec.features[-(i + 2)]
        self.channels["logits"] = self.num_classes

    @classmethod
    def from_block(cls, block: Mapping, state_dict: Mapping[str, torch.Tensor], device, profile="accurate"):
        spec = parse_block(block)
        return cls(spec, load_torch(block, state_dict), device, get_profile(profile, cls.FUSED_NORM_ENV) if isinstance(profile, str) else profile)

    def forward_device(self, x, keep_stages: bool = False) -> Dict[str, object]:
        """x: device tensor [1, D, H, W, pad32(Cin)]. Returns {stage name: device tensor}; only 'logits'
        unless keep_stages."""
        out = {}
        self.stage_seconds = {}
        t0 = time.perf_counter()

        def mark(name):
            nonlocal t0
            if keep_stages:
                ttnn.synchronize_device(self.device)
                self.stage_seconds[name] = time.perf_counter() - t0
                t0 = time.perf_counter()

        for b in self.stem:
            x = b(x)
        if self.stem:
            mark("stem")
            if keep_stages:
                out["stem"] = x
        skips = []
        for i, blocks in enumerate(self.enc):
            for b in blocks:
                x = b(x)
            skips.append(x)
            mark(f"enc{i}")
            if keep_stages:
                out[f"enc{i}"] = x
        x = skips[-1]
        for i, (up, blocks) in enumerate(zip(self.up, self.dec)):
            u = up(x)
            mark(f"dec{i}.up")
            if keep_stages:
                out[f"dec{i}.up"] = u
            x = ops.concat_channels(u, skips[-(i + 2)])
            if not keep_stages:
                ttnn.deallocate(u)
            for b in blocks:
                x = b(x)
            mark(f"dec{i}")
            if keep_stages:
                out[f"dec{i}"] = x
        out["logits"] = self.head(x)
        mark("logits")
        return out

    def stages(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Host fp32 [1, C, D, H, W] (or [1, C, H, W]) -> {stage: host fp32 NC[D]HW}, like forward_with_stages."""
        trace.release()
        dev = self.forward_device(ops.to_device(x, self.device), keep_stages=True)
        return {k: ops.to_host(v, self.channels[k], self.spec.ndim) for k, v in dev.items()}

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Host fp32 [1, C, D, H, W] -> host fp32 logits. With `traced` ($<TRACE_ENV>), replayed through trace.py
        from the second call of a shape on."""
        if self.traced and tuple(x.shape) in self._compiled:
            return trace.forward(self, x)
        return self.untraced(x)

    def untraced(self, x: torch.Tensor) -> torch.Tensor:
        """Host fp32 [1, C, D, H, W] -> host fp32 logits, op by op, after releasing any live trace."""
        shape = tuple(x.shape)
        trace.release()
        dev = self.forward_device(ops.to_device(x, self.device))
        out = ops.to_host(dev["logits"], self.num_classes, self.spec.ndim)
        ttnn.deallocate(dev["logits"])
        self._compiled.add(shape)
        return out
