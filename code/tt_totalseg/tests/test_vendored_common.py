"""The vendored tt_med_common is the pinned version, unedited (tt-med-common tools/vendor.py writes the copy and pin)."""

from tt_totalseg._vendor.tt_med_common import pin

PINNED_VERSION = "0.4.1"


def test_vendored_tt_med_common_matches_its_pin():
    assert pin.verify(expected_version=PINNED_VERSION) == []
