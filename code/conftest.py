"""Release v0.2: the v1 frozen gates, fp32 reference outputs, goldens and v1 accuracy records are not in this repository.

Accuracy check v2 results and their evidence ship (docs/ACCURACY.md); the v1 files that older host tests
read do not. A host test that stops because one of those files is missing is reported as skipped with the path,
not as a failure. Any other error still fails the test.
"""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import pytest

REASON = "requires v1 validation files not shipped in this release (accuracy check v2 results: docs/ACCURACY.md)"
NOT_SHIPPED = (
    "*.gates.json", "*.reference.json", "*.reference.seg.nii.gz", "*goldens*", "*/eval/*", "*/packaging/evidence/*",
    "*/packaging/upstream/*/evidence/*", "*/docs/implementation-parity.md", "*/packaging/card_tables.md",
    "*.card.tmpl.yaml", "*/media/demo_transcript.md",
)
# Tests that need a file or registry field this release leaves out but do not stop on a missing file (they check that
# committed records exist, or run a subprocess that does). Filled in per repo by ports/tools/v01_public.py.
REQUIRES_EXCLUDED: tuple[str, ...] = (
    'code/tt_totalseg/tests/test_e2e_variants_gates.py::test_every_committed_negative_control_fails_the_gates_or_is_recorded_as_passing',
    'code/tt_totalseg/tests/test_eval_variants_host.py::test_a_device_rerun_never_overwrites_a_committed_result',
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.nodeid in REQUIRES_EXCLUDED or f"code/{item.nodeid}" in REQUIRES_EXCLUDED:   # rootdir code/
            item.add_marker(pytest.mark.skip(reason=REASON))


def _not_shipped(name: str) -> str | None:
    path = Path(name).absolute().as_posix()
    if any(fnmatch.fnmatch(path, p) for p in NOT_SHIPPED):
        return path
    return None


def _missing_release_file(exc: BaseException | None) -> str | None:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        name = getattr(exc, "filename", None)
        if isinstance(exc, FileNotFoundError) and name and _not_shipped(str(name)):
            return _not_shipped(str(name))
        exc = exc.__cause__ or exc.__context__
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None:
        path = _missing_release_file(call.excinfo.value)
        if path:
            report.outcome = "skipped"
            report.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: {REASON}: {path}")


MISSING = re.compile(r"FileNotFoundError: \[Errno 2\] No such file or directory: '([^']+)'")


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if report.failed:
        m = MISSING.search(str(report.longrepr))
        path = m and _not_shipped(m.group(1))
        if path:
            report.outcome = "skipped"
            report.longrepr = (str(collector.path), 0, f"Skipped: {REASON}: {path}")
