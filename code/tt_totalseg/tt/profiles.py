"""Precision profiles: the shared engine's table (`tt_med_common.unet.profiles`, vendored under `tt_totalseg._vendor`),
with fused_norm switchable through $TT_TOTALSEG_FUSED_NORM."""
from tt_totalseg._vendor.tt_med_common.unet import profiles as _profiles
from tt_totalseg._vendor.tt_med_common.unet.profiles import DEFAULT_PROFILE, PROFILES, Profile  # noqa: F401

FUSED_NORM_ENV = "TT_TOTALSEG_FUSED_NORM"


def get_profile(name: str) -> Profile:
    """PROFILES[name], with fused_norm from $TT_TOTALSEG_FUSED_NORM (1 = fused generic_op, 0 = TTNN composite) when set."""
    return _profiles.get_profile(name, FUSED_NORM_ENV)
