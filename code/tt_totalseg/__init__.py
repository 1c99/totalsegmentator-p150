"""TotalSegmentator on one Tenstorrent Blackhole p150: `from tt_totalseg import TotalSegmentator`.

Importing the package loads nothing heavy; `TotalSegmentator` (torch, nnU-Net) is imported on first access.
"""
__version__ = "0.2.2"
PACKAGE_REPO = "1c99/totalsegmentator-p150"
# Where the weights come from: the TotalSegmentator authors' GitHub weight releases, pinned per zip in
# variants/registry.json. Nothing is re-hosted.
UPSTREAM_RELEASES = "https://github.com/wasserth/TotalSegmentator/releases"

__all__ = ["TotalSegmentator", "SegmentationOutput", "PACKAGE_REPO", "UPSTREAM_RELEASES", "__version__"]


def __getattr__(name):
    if name in ("TotalSegmentator", "SegmentationOutput"):
        from tt_totalseg import api
        return getattr(api, name)
    raise AttributeError(name)
