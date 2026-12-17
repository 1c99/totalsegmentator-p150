"""Accuracy gates v2: the pre-registered noise-envelope rule (tt-med docs/GATES_V2_PREREG.md).

A row passes when d(device, ref_fp32) <= K * d(ref_bf16, ref_fp32) + floor(type), both references computed on the
same CPU in the canonical environment of `refmanifest`. K, the floors and the type table were registered before any
v2 measurement; the host tests compare them with the pre-registration.
"""

from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass

VERSION = 2
K = 1.5
FLOORS = {"similarity": 1e-5, "agreement": 1e-3, "relative_error": 2e-3, "abs_unitless": 2e-3,
          "abs_mm": 0.1, "abs_deg": 0.1, "psnr_db": 1e-5}
OUT_OF_ENVELOPE = "out_of_envelope"

_DISTANCE = {
    "similarity": lambda s: max(0.0, 1.0 - s),
    "agreement": lambda s: max(0.0, 1.0 - s),
    "relative_error": lambda v: v,
    "abs_unitless": lambda v: v,
    "abs_mm": lambda v: v,
    "abs_deg": lambda v: v,
    "psnr_db": lambda v: 10.0 ** (-v / 10.0),
}

# First match wins: an error of a Dice or IoU is abs_unitless before "dice" makes it agreement.
METRIC_TYPE_RULES = (
    (r"psnr_db$", "psnr_db"),
    (r"_mm(_max)?$", "abs_mm"),
    (r"_deg(_max)?$", "abs_deg"),
    (r"nrmse", "relative_error"),
    (r"abs_err|abs_delta|delta_dsc|gripper_abs", "abs_unitless"),
    (r"pcc|cosine|spearman", "similarity"),
    (r"agreement|dice|overlap|first_token|top1|in_top5|prefix|near_tie|_match", "agreement"),
)

PASS, FAIL, INCONCLUSIVE, NO_DATA, NOT_GATED = "PASS", "FAIL", "INCONCLUSIVE", "NO-DATA", "NOT-GATED"


@dataclass(frozen=True)
class Ref:
    """One reference output as the manifest records it. status: ok, not_computable, missing, checksum_mismatch or
    off_canonical (made outside the canonical environment)."""
    status: str
    tensor_sha256: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class Row:
    """One gate row: the port's metric of the device output and of ref_bf16, both against ref_fp32."""
    key: str
    metric: str
    device: float | None
    ref_bf16: float | None
    fp32: Ref
    bf16: Ref


@dataclass(frozen=True)
class Result:
    key: str
    verdict: str
    type: str
    d_device: float | None
    e_ref: float | None
    bound: float | None
    reason: str


def metric_type(metric: str, overrides: dict | None = None) -> str:
    """The pre-registered type of `metric`; a port's committed `gates_v2.metrics.json` entry overrides it."""
    if overrides and metric in overrides:
        return overrides[metric]
    for pattern, kind in METRIC_TYPE_RULES:
        if re.search(pattern, metric):
            return kind
    raise KeyError(f"metric {metric!r} has no v2 type; add it to the port's gates_v2.metrics.json")


def _finite(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def _reference_verdict(row: Row) -> tuple[str, str] | None:
    refs = {"ref_fp32": row.fp32, "ref_bf16": row.bf16}
    for name, ref in refs.items():
        if ref.status == "not_computable":
            return NO_DATA, f"{name} not computable: {ref.reason}"
    for name, ref in refs.items():
        if ref.status != "ok" or not ref.tensor_sha256:
            return INCONCLUSIVE, f"{name} {ref.status if ref.status != 'ok' else 'has no tensor_sha256'}"
    if row.fp32.tensor_sha256 == row.bf16.tensor_sha256:
        return NO_DATA, "ref_bf16 and ref_fp32 are the same computation (equal tensor_sha256)"
    if not _finite(row.ref_bf16):
        return INCONCLUSIVE, f"e_ref metric is {row.ref_bf16!r}"
    return None


def evaluate(row: Row, overrides: dict | None = None) -> Result:
    """The v2 verdict of one row (GATES_V2_PREREG.md section 4)."""
    kind = metric_type(row.metric, overrides)
    if kind == OUT_OF_ENVELOPE:
        return Result(row.key, NOT_GATED, kind, None, None, None, "not a comparison with ref_fp32")
    early = _reference_verdict(row)
    if early:
        return Result(row.key, early[0], kind, None, None, None, early[1])
    distance = _DISTANCE[kind]
    e_ref = distance(float(row.ref_bf16))
    bound = K * e_ref + FLOORS[kind]
    if not _finite(row.device):
        return Result(row.key, FAIL, kind, None, e_ref, bound, f"device metric is {row.device!r}")
    d = distance(float(row.device))
    ok = d <= bound
    return Result(row.key, PASS if ok else FAIL, kind, d, e_ref, bound,
                  f"d_device {d:.6g} {'<=' if ok else '>'} {K} * {e_ref:.6g} + {FLOORS[kind]:g}")


def port_verdict(results) -> str:
    """FAIL if any row fails, else INCONCLUSIVE if any is, else PASS if any row passes, else NO-DATA."""
    verdicts = {r.verdict for r in results}
    for v in (FAIL, INCONCLUSIVE, PASS):
        if v in verdicts:
            return v
    return NO_DATA
