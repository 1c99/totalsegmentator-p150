"""The vendoring pin: a port carries this package as `<package>/_vendor/tt_med_common/` next to
`tt_med_common.pin.json`, which records the version, the tt-med-common commit it was copied from and the sha256 of
every file. `verify()` run from the vendored copy checks that copy against its pin, so a hand edit of the copy (or a
copy of another version) fails the port's host tests instead of drifting from the one source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import __version__

HERE = Path(__file__).resolve().parent
PIN_NAME = "tt_med_common.pin.json"


def tree_files(root: Path = HERE) -> dict[str, str]:
    """{posix path relative to root: sha256} of every file of the package, caches left out."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def verify(root: Path = HERE, expected_version: str | None = None) -> list[str]:
    """Differences between the package at `root` and the pin beside it; [] when they match."""
    pin_path = root.parent / PIN_NAME
    if not pin_path.exists():
        return [f"{pin_path.name}: missing"]
    pin = json.loads(pin_path.read_text())
    out = []
    if pin["version"] != __version__:
        out.append(f"version {__version__} != pinned {pin['version']}")
    if expected_version is not None and pin["version"] != expected_version:
        out.append(f"pinned version {pin['version']} != the {expected_version} this port needs")
    files = tree_files(root)
    out += [f"{f}: not in the pin" for f in sorted(set(files) - set(pin["files"]))]
    out += [f"{f}: missing" for f in sorted(set(pin["files"]) - set(files))]
    out += [f"{f}: changed" for f in sorted(set(files) & set(pin["files"])) if files[f] != pin["files"][f]]
    return out
