"""tt/profiles.py: the norm path a network is built with follows $TT_TOTALSEG_FUSED_NORM over the profile default."""
import pytest

from tt_totalseg.tt.profiles import FUSED_NORM_ENV, PROFILES, get_profile


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_without_the_env_a_profile_is_the_table_entry_with_the_fused_kernel(monkeypatch, name):
    monkeypatch.delenv(FUSED_NORM_ENV, raising=False)
    assert get_profile(name) == PROFILES[name] and PROFILES[name].fused_norm


@pytest.mark.parametrize("value, fused", [("1", True), ("0", False), ("true", True), ("false", False)])
def test_the_env_selects_the_fused_kernel_or_the_composite(monkeypatch, value, fused):
    monkeypatch.setenv(FUSED_NORM_ENV, value)
    p = get_profile("fast")
    assert p.fused_norm is fused and p.norm_dtype == PROFILES["fast"].norm_dtype


def test_an_unknown_env_value_is_refused(monkeypatch):
    monkeypatch.setenv(FUSED_NORM_ENV, "maybe")
    with pytest.raises(ValueError, match=FUSED_NORM_ENV):
        get_profile("accurate")
