"""Precision profiles. One table; every precision knob the TT network reads lives here.

Both profiles keep bf16 activations and bf16 weights between ops: ttsim v1.12.1 does not support fp32 conv3d, and
conv3d rejects bfloat8_b weights (its validation needs bf16 or fp32, matching the activation dtype). The profiles
differ in matmul fidelity and in norm_dtype.

InstanceNorm runs as the fused generic_op (tt_med_common/fused_norm.py) by default: on the p150a every served
TotalSegmentator variant passed its end-to-end gates with it in both profiles (totalsegmentator-p150
packaging/evidence/p150/wavefive-r7-9700x/e2e_fused/). Its statistics are fp32 on the SFPU and norm_dtype is the L1 format of gamma, beta, scale and shift. fused_norm=False (the port's fused-norm switch = 0) is
the TTNN composite, whose statistics and affine math run in norm_dtype.

LoFi is not used: on the 32->118 seg head it scales outputs about 2% low (PCC 0.99989, NRMSE 0.026 in the op test),
a systematic bias the op test rejects.
"""
import os
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class Profile:
    name: str
    conv_fidelity: str          # 3x3x3 / strided / residual-projection conv3d
    upsample_fidelity: str      # 1x1x1 conv3d to prod(stride)*Cout before the pixel shuffle
    head_fidelity: str          # 1x1x1 seg head
    fp32_dest_acc: bool
    norm_dtype: str             # dtype of the InstanceNorm statistics and of x*scale+shift
    norm_fidelity: str
    fused_norm: bool = True     # InstanceNormAct as one generic_op (fused_norm.py); False: the TTNN composite


PROFILES = {
    "fast": Profile("fast", conv_fidelity="HiFi2", upsample_fidelity="HiFi2", head_fidelity="HiFi2",
                    fp32_dest_acc=True, norm_dtype="bfloat16", norm_fidelity="HiFi2"),
    "accurate": Profile("accurate", conv_fidelity="HiFi4", upsample_fidelity="HiFi4", head_fidelity="HiFi4",
                        fp32_dest_acc=True, norm_dtype="float32", norm_fidelity="HiFi4"),
}
DEFAULT_PROFILE = "accurate"
_SWITCH = {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}


def get_profile(name: str, fused_norm_env: Optional[str] = None) -> Profile:
    """PROFILES[name], with fused_norm from $<fused_norm_env> (1 = fused generic_op, 0 = TTNN composite) when set."""
    p = PROFILES[name]
    v = os.environ.get(fused_norm_env, "").strip().lower() if fused_norm_env else ""
    if not v:
        return p
    if v not in _SWITCH:
        raise ValueError(f"{fused_norm_env}={v!r}; expected 1 or 0")
    return replace(p, fused_norm=_SWITCH[v])
