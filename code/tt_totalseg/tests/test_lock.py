"""requirements.lock is an installable host lock: no machine-local paths, numpy and torch as in the tt-metal image,
and every pyproject requirement (with extras) satisfied. Repo files only; skipped where the repo root is not present."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LOCK, PYPROJECT = ROOT / "requirements.lock", ROOT / "pyproject.toml"
pytestmark = pytest.mark.skipif(not LOCK.is_file(), reason="repo root not present (installed package)")


def _pins() -> dict:
    out = {}
    for line in LOCK.read_text().splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, ver = line.split("==", 1)
            out[re.sub(r"[-_.]+", "-", name.strip().lower())] = ver.split(";")[0].strip()
    return out


def test_lock_has_no_machine_local_lines():
    bad = [ln for ln in LOCK.read_text().splitlines()
           if not ln.lstrip().startswith("#") and ("file:" in ln or " @ /" in ln or ln.startswith("-e "))]
    assert not bad, bad


def test_lock_numpy_and_torch_match_the_tt_metal_image():
    pins = _pins()
    assert int(pins["numpy"].split(".")[0]) < 2, pins["numpy"]
    assert pins["torch"] == "2.11.0+cpu", pins["torch"]


def test_every_pyproject_requirement_is_satisfied_by_the_lock():
    tomllib = pytest.importorskip("tomllib")
    from packaging.requirements import Requirement
    proj = tomllib.loads(PYPROJECT.read_text())["project"]
    reqs = list(proj["dependencies"]) + [r for extra in proj.get("optional-dependencies", {}).values() for r in extra]
    pins = _pins()
    bad = []
    for r in map(Requirement, reqs):
        v = pins.get(re.sub(r"[-_.]+", "-", r.name.lower()))
        if v is None or not r.specifier.contains(v, prereleases=True):
            bad.append(f"{r} (lock {v})")
    assert not bad, bad
    numpy_req = next(Requirement(r) for r in proj["dependencies"] if r.startswith("numpy"))
    assert not numpy_req.specifier.contains("2.0.0"), "pyproject must keep numpy < 2, as tt-model.yaml does"
