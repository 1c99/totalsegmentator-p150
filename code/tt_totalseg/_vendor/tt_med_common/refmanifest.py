"""The v2 reference manifest: what made each fp32 and bf16 CPU reference, and the sha256 of each one.

Format `tt-med/reference-manifest/v2` (tt-med docs/GATES_V2_PREREG.md section 5). The canonical environment
variables must be set before Python starts, because torch reads them at import; `host_env()` records what held.
The manifest never records a host name, user name, address or home path.
"""

from __future__ import annotations

import hashlib
import os
import platform
from pathlib import Path

import numpy as np
import torch

from .gates_v2 import Ref

SCHEMA = "tt-med/reference-manifest/v2"
HOST_LABEL = "wavefive-r7-9700x"
CANONICAL_ENV = {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "AVX2,STRICT", "ONEDNN_MAX_CPU_ISA": "AVX2",
                 "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
CANONICAL_CAPABILITY = "AVX2"
CANONICAL_THREADS = 8
CANONICAL_TORCH = "2.11.0+cpu"
ROLES = ("fp32", "bf16")


def tensor_sha256(t: torch.Tensor) -> str:
    """sha256 of `t` as contiguous little-endian float32 bytes; a bf16 tensor upcasts exactly."""
    a = t.detach().to(torch.float32).contiguous().cpu().numpy()
    return hashlib.sha256(a.astype("<f4", copy=False).tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def host_env() -> dict:
    """The reference host as the manifest records it, with `deviations` from the canonical environment."""
    h = {"label": HOST_LABEL, "cpu": _cpu_model(), "os": f"{platform.system()} {platform.release()}",
         "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
         "aten_cpu_capability": torch.backends.cpu.get_cpu_capability(), "torch_threads": torch.get_num_threads(),
         "interop_threads": torch.get_num_interop_threads(), "mkl": torch.backends.mkl.is_available(),
         "mkldnn": torch.backends.mkldnn.is_available(),
         "env": {k: os.environ.get(k) for k in CANONICAL_ENV}}
    h["deviations"] = deviations(h)
    return h


def deviations(host: dict) -> list[str]:
    """Settings of `host` off the canonical environment. Another torch counts unless `torch_reason` says why."""
    out = [f"{k}={host['env'].get(k)}" for k, v in CANONICAL_ENV.items() if host["env"].get(k) != v]
    if host["aten_cpu_capability"] != CANONICAL_CAPABILITY:
        out.append(f"aten_cpu_capability={host['aten_cpu_capability']}")
    if host["torch_threads"] != CANONICAL_THREADS:
        out.append(f"torch_threads={host['torch_threads']}")
    if host["torch"] != CANONICAL_TORCH and not host.get("torch_reason"):
        out.append(f"torch={host['torch']}")
    return out


def _role(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"role {role!r} is not one of {ROLES}")
    return role


def entry(root: Path, path: Path, *, role: str, sample: str, split: str, tensor: torch.Tensor) -> dict:
    """A computed reference: its file under `root` and the digest of the output tensor the metric compares."""
    rel = Path(path).resolve().relative_to(Path(root).resolve())
    return {"role": _role(role), "sample": sample, "split": split, "status": "ok", "path": rel.as_posix(),
            "sha256": file_sha256(path), "bytes": Path(path).stat().st_size, "tensor_sha256": tensor_sha256(tensor)}


def not_computable(*, role: str, sample: str, split: str, reason: str) -> dict:
    """A reference that could not be computed exactly, even streamed layer by layer; its metrics are NO-DATA."""
    return {"role": _role(role), "sample": sample, "split": split, "status": "not_computable", "reason": reason}


def build(port: str, port_commit: str, entries: list[dict], host: dict | None = None) -> dict:
    host = dict(host or host_env())
    host["deviations"] = deviations(host)
    keys = [(e["role"], e["sample"], e["split"]) for e in entries]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise ValueError(f"duplicate entries {sorted(dup)}")
    return {"schema": SCHEMA, "port": port, "port_commit": port_commit, "host": host, "entries": entries}


def verify(doc: dict, root: Path) -> list[str]:
    """Problems of a manifest against the files under `root`: schema, host deviations, missing or changed files."""
    problems = [] if doc.get("schema") == SCHEMA else [f"schema {doc.get('schema')!r}"]
    problems += [f"host off canonical: {d}" for d in doc["host"].get("deviations", [])]
    for e in doc["entries"]:
        if e["status"] != "ok":
            continue
        p = Path(root) / e["path"]
        if not p.is_file():
            problems.append(f"{e['path']}: missing")
        elif file_sha256(p) != e["sha256"]:
            problems.append(f"{e['path']}: sha256 differs from the manifest")
    return problems


def ref_for(doc: dict, root: Path, *, role: str, sample: str, split: str) -> Ref:
    """The `gates_v2.Ref` of one reference: ok only when the file matches and the host was canonical."""
    for e in doc["entries"]:
        if (e["role"], e["sample"], e["split"]) != (role, sample, split):
            continue
        if e["status"] == "not_computable":
            return Ref("not_computable", reason=e["reason"])
        p = Path(root) / e["path"]
        if not p.is_file():
            return Ref("missing")
        if file_sha256(p) != e["sha256"]:
            return Ref("checksum_mismatch", e["tensor_sha256"])
        if doc["host"].get("deviations"):
            return Ref("off_canonical", e["tensor_sha256"])
        return Ref("ok", e["tensor_sha256"])
    return Ref("missing")
