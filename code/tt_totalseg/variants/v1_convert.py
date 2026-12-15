"""Convert a TotalSegmentator v1 (nnU-Net v1 Generic_UNet) checkpoint into an nnU-Net v2 PlainConvUNet.

Generic_UNet as nnUNetTrainerV2.initialize_network builds it is the same graph as PlainConvUNet:
  encoder stage d: n convs (Conv3d+bias -> InstanceNorm3d(affine, eps 1e-5) -> LeakyReLU 0.01), first conv
                   strided by pool_op_kernel_sizes[d-1] (convolutional pooling)
  decoder stage u: ConvTranspose3d(kernel=stride=pool kernel, no bias) -> concat(up, skip) -> 2 convs
  seg head:        1x1x1 conv, no bias, on the last decoder stage (deep supervision off at inference)
Two differences are parameter-only: v1 transposed convs and seg heads have no bias, v2 has one. The
conversion sets those biases to zero, which is exact. Equivalence is proven numerically, not assumed.

Key map (v1 -> v2):
  conv_blocks_context.{d}.blocks.{i}.{conv,instnorm}        -> encoder.stages.{d}.0.convs.{i}.{conv,norm}   d < last
  conv_blocks_context.{last}.{j}.blocks.0.{conv,instnorm}   -> encoder.stages.{last}.0.convs.{j}.{conv,norm}
  conv_blocks_localization.{u}.{j}.blocks.0.{conv,instnorm} -> decoder.stages.{u}.convs.{j}.{conv,norm}
  tu.{u}.weight                                             -> decoder.transpconvs.{u}.weight (bias = 0)
  seg_outputs.{u}.weight                                    -> decoder.seg_layers.{u}.weight (bias = 0)
"""
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn

PLAIN_CONV_UNET = "dynamic_network_architectures.architectures.unet.PlainConvUNet"
REQ_IMPORT = ["conv_op", "norm_op", "dropout_op", "nonlin"]


@dataclass
class V1Model:
    plans: dict
    stage_plans: dict
    state_dict: Dict[str, torch.Tensor]
    trainer: str
    num_classes: int          # including background

    @property
    def patch_size(self):
        return [int(x) for x in self.stage_plans["patch_size"]]

    @property
    def spacing(self):
        return [float(x) for x in self.stage_plans["current_spacing"]]


def load_v1(trainer_dir: Path, fold: int = 0) -> V1Model:
    plans = pickle.load(open(trainer_dir / "plans.pkl", "rb"))
    assert plans["num_stages"] == 1, "TotalSegmentator v1 3d_fullres plans have one stage"
    ckpt = torch.load(trainer_dir / f"fold_{fold}" / "model_final_checkpoint.model", map_location="cpu", weights_only=False)
    meta = pickle.load(open(trainer_dir / f"fold_{fold}" / "model_final_checkpoint.model.pkl", "rb"))
    return V1Model(plans, plans["plans_per_stage"][0], ckpt["state_dict"], meta["name"], plans["num_classes"] + 1)


def build_generic_unet(m: V1Model) -> nn.Module:
    """The v1 network exactly as nnUNetTrainerV2.initialize_network builds it, weights loaded strict."""
    from nnunet.network_architecture.generic_UNet import Generic_UNet
    from nnunet.network_architecture.initialization import InitWeights_He
    pools, convs = m.stage_plans["pool_op_kernel_sizes"], m.stage_plans["conv_kernel_sizes"]
    net = Generic_UNet(m.plans["num_modalities"], m.plans["base_num_features"], m.num_classes, len(pools),
                       m.plans["conv_per_stage"], 2, nn.Conv3d, nn.InstanceNorm3d, {"eps": 1e-5, "affine": True},
                       nn.Dropout3d, {"p": 0, "inplace": True}, nn.LeakyReLU, {"negative_slope": 1e-2, "inplace": True},
                       True, False, lambda x: x, InitWeights_He(1e-2), pools, convs, False, True, True)
    net.load_state_dict(m.state_dict, strict=True)
    net.do_ds = False
    return net.eval()


def arch_block(m: V1Model) -> Tuple[str, dict, list]:
    """(network_class_name, arch_kwargs, arch_kwargs_req_import) in nnU-Net v2 plans form."""
    pools, convs = m.stage_plans["pool_op_kernel_sizes"], m.stage_plans["conv_kernel_sizes"]
    n_stages = len(convs)
    base, cap = m.plans["base_num_features"], 320
    feats = [min(base * 2 ** i, cap) for i in range(n_stages)]
    cps = m.plans["conv_per_stage"]
    kwargs = {
        "n_stages": n_stages, "features_per_stage": feats, "conv_op": "torch.nn.modules.conv.Conv3d",
        "kernel_sizes": [[int(k) for k in ks] for ks in convs],
        "strides": [[1, 1, 1]] + [[int(p) for p in ps] for ps in pools],
        "n_conv_per_stage": [cps] * n_stages, "n_conv_per_stage_decoder": [cps] * (n_stages - 1),
        "conv_bias": True, "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
        "norm_op_kwargs": {"eps": 1e-05, "affine": True}, "dropout_op": None, "dropout_op_kwargs": None,
        "nonlin": "torch.nn.LeakyReLU", "nonlin_kwargs": {"negative_slope": 0.01, "inplace": True},
    }
    return PLAIN_CONV_UNET, kwargs, list(REQ_IMPORT)


def build_plain_conv_unet(m: V1Model) -> nn.Module:
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    cls, kwargs, req = arch_block(m)
    return get_network_from_plans(cls, kwargs, req, m.plans["num_modalities"], m.num_classes,
                                  allow_init=False, deep_supervision=False)


_ENC = re.compile(r"conv_blocks_context\.(\d+)\.blocks\.(\d+)\.(conv|instnorm)\.(weight|bias)")
_ENC_LAST = re.compile(r"conv_blocks_context\.(\d+)\.(\d+)\.blocks\.0\.(conv|instnorm)\.(weight|bias)")
_DEC = re.compile(r"conv_blocks_localization\.(\d+)\.(\d+)\.blocks\.0\.(conv|instnorm)\.(weight|bias)")
_TU = re.compile(r"tu\.(\d+)\.weight")
_SEG = re.compile(r"seg_outputs\.(\d+)\.weight")


def _v2_key(k: str) -> str:
    layer = {"conv": "conv", "instnorm": "norm"}
    if mm := _ENC.fullmatch(k):
        return f"encoder.stages.{mm[1]}.0.convs.{mm[2]}.{layer[mm[3]]}.{mm[4]}"
    if mm := _ENC_LAST.fullmatch(k):
        return f"encoder.stages.{mm[1]}.0.convs.{mm[2]}.{layer[mm[3]]}.{mm[4]}"
    if mm := _DEC.fullmatch(k):
        return f"decoder.stages.{mm[1]}.convs.{mm[2]}.{layer[mm[3]]}.{mm[4]}"
    if mm := _TU.fullmatch(k):
        return f"decoder.transpconvs.{mm[1]}.weight"
    if mm := _SEG.fullmatch(k):
        return f"decoder.seg_layers.{mm[1]}.weight"
    raise KeyError(f"unmapped v1 key {k}")


def _canonical(k: str) -> str:
    """PlainConvUNet registers each tensor under several names (decoder.encoder.* shares the encoder,
    all_modules.{0,1} share conv/norm). Map an alias to the one name _v2_key produces."""
    k = re.sub(r"^decoder\.encoder\.", "encoder.", k)
    return re.sub(r"\.all_modules\.0\.", ".conv.", re.sub(r"\.all_modules\.1\.", ".norm.", k))


def convert_state_dict(m: V1Model, target: nn.Module) -> Dict[str, torch.Tensor]:
    """v2 state_dict for `target`. Every v1 tensor is used; every v2 key is filled (zeros only for the two bias kinds)."""
    src = {_v2_key(k): v.clone() for k, v in m.state_dict.items()}
    out, used = {}, set()
    for k, v in target.state_dict().items():
        c = _canonical(k)
        if c in src:
            out[k] = src[c]
            used.add(c)
        elif re.fullmatch(r"decoder\.(transpconvs|seg_layers)\.\d+\.bias", c):
            out[k] = torch.zeros_like(v)
        else:
            raise KeyError(f"no source for v2 key {k}")
        assert out[k].shape == v.shape, f"{k}: {tuple(out[k].shape)} vs {tuple(v.shape)}"
    assert used == set(src), f"unused v1 tensors: {sorted(set(src) - used)[:5]}"
    return out


def convert(m: V1Model) -> Tuple[nn.Module, Dict[str, torch.Tensor]]:
    net = build_plain_conv_unet(m)
    sd = convert_state_dict(m, net)
    net.load_state_dict(sd, strict=True)
    return net.eval(), sd
