#!/usr/bin/env python3
"""Every dependency of pyproject.toml (and its extras) is satisfied by a pin in requirements.lock."""
import re
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
proj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
pins = {}
for line in (ROOT / "requirements.lock").read_text().splitlines():
    if "==" in line and not line.startswith("#"):
        name, ver = line.split("==", 1)
        pins[re.sub(r"[-_.]+", "-", name.lower())] = ver.strip()
reqs = list(proj["dependencies"]) + [r for extra in proj.get("optional-dependencies", {}).values() for r in extra]
bad = []
for r in map(Requirement, reqs):
    v = pins.get(re.sub(r"[-_.]+", "-", r.name.lower()))
    if v is None or not r.specifier.contains(v, prereleases=True):
        bad.append(f"{r} (lock: {v})")
print(f"{len(reqs) - len(bad)} of {len(reqs)} pyproject requirements satisfied by requirements.lock" + (f"; unsatisfied: {bad}" if bad else ""))
sys.exit(1 if bad else 0)
