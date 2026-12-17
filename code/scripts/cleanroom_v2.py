"""Clean-room v2 accuracy run (tt-med docs/GATES_V2_PREREG.md): the fp32 and bf16 CPU references with their
manifest, the device outputs of every profile, and the v2 verdict of every gate row.

    python code/scripts/cleanroom_v2.py refs [--jobs N]           # canonical CPU environment, under ~/.ram.lock
    python code/scripts/cleanroom_v2.py device [--profile P ...]  # under ~/.p150.lock, then scores
    python code/scripts/cleanroom_v2.py score

The port-specific part (inputs, reference model, device model, metrics) is `cleanroom_v2_port.py` beside this file.
References and device outputs go to eval/cache/v2/ (not committed); the manifest is eval/v2/reference_manifest.v2.json
and the verdicts go to packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cleanroom_v2_port as port  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "eval" / "cache" / "v2"
MANIFEST = ROOT / "eval" / "v2" / "reference_manifest.v2.json"
METRICS_JSON = ROOT / "eval" / "gates_v2.metrics.json"
EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "cleanroom-v2"
SAMPLE = "all"   # one manifest entry per (role, split): the stacked outputs of every sample of the split

gates_v2, refmanifest = port.gates_v2, port.refmanifest


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _clean_head() -> str:
    if _git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("the port has uncommitted changes: commit them first, the manifest records port_commit")
    return _git("rev-parse", "HEAD")


def _flat(outs: dict[str, torch.Tensor]) -> torch.Tensor:
    """The compared output of a split as one tensor: every output, flattened, in key order."""
    return torch.cat([outs[k].detach().float().reshape(-1) for k in sorted(outs)])


def _save(path: Path, outs: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().contiguous() for k, v in outs.items()}, str(path))


def _ref_path(split: str, role: str) -> Path:
    return CACHE / f"{split}.{role}.safetensors"


def _dev_path(split: str, profile: str) -> Path:
    return CACHE / f"{split}.device.{profile}.safetensors"


def _overrides() -> dict:
    if not METRICS_JSON.is_file():
        return {}
    return {k: v["type"] for k, v in json.loads(METRICS_JSON.read_text())["metrics"].items()}


ROLES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _entry_path(split: str, role: str) -> Path:
    return CACHE / f"{split}.{role}.entry.json"


def _ref_one(role: str, split: str, run=None) -> dict:
    """Compute one reference output, save it and return its manifest entry."""
    s = port.load_split(split)
    t0 = dt.datetime.now()
    outs = (run or port.reference(ROLES[role]))(s)
    path = _ref_path(split, role)
    _save(path, outs)
    e = refmanifest.entry(ROOT, path, role=role, sample=SAMPLE, split=split, tensor=_flat(outs))
    e["computed_at_commit"] = _git("rev-parse", "HEAD")
    print(f"{role} {split}: n={len(s.names)} {(dt.datetime.now() - t0).total_seconds():.1f}s "
          f"tensor_sha256={e['tensor_sha256'][:16]}", flush=True)
    return e


def ref_one(args) -> None:
    """One (role, split) in its own process, for `refs --jobs N`."""
    _entry_path(args.split, args.role).write_text(json.dumps(_ref_one(args.role, args.split)) + "\n")


def _kept(role: str, split: str) -> dict | None:
    """The entry of an earlier `ref-one` of (role, split) whose output file still matches it, for `refs --resume`."""
    p = _entry_path(split, role)
    if not p.is_file():
        return None
    e = json.loads(p.read_text())
    f = ROOT / e["path"]
    return e if f.is_file() and refmanifest.file_sha256(f) == e["sha256"] else None


def _parallel(todo: list[tuple[str, str]], jobs: int, resume: bool) -> dict:
    """Each (role, split) in its own process, `jobs` at a time; the bf16 CPU kernels of the canonical environment run
    on one thread, so separate processes are what uses the cores. Every process gets the same environment. With
    `resume`, a (role, split) whose earlier output still matches its entry is kept (its entry names the commit that
    computed it)."""
    from concurrent.futures import ThreadPoolExecutor

    logs = CACHE / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def one(rs):
        role, split = rs
        kept = _kept(role, split) if resume else None
        if kept:
            print(f"[kept] {role} {split}: computed at {kept.get('computed_at_commit', '?')[:12]} "
                  f"tensor_sha256={kept['tensor_sha256'][:16]}", flush=True)
            return kept
        _entry_path(split, role).unlink(missing_ok=True)
        with open(logs / f"{split}.{role}.log", "w") as log:
            rc = subprocess.run([sys.executable, __file__, "ref-one", "--role", role, "--split", split],
                                stdout=log, stderr=subprocess.STDOUT).returncode
        line = (logs / f"{split}.{role}.log").read_text().strip().splitlines()[-1:]
        print(f"[rc={rc}] {line[0] if line else ''}", flush=True)
        if rc:
            raise RuntimeError(f"{role} {split} failed (rc {rc}); see {logs / f'{split}.{role}.log'}")
        return json.loads(_entry_path(split, role).read_text())

    with ThreadPoolExecutor(jobs) as ex:
        return dict(zip(todo, ex.map(one, todo)))


def refs(args) -> None:
    host = refmanifest.host_env()
    reason = getattr(port, "TORCH_REASON", None)
    if reason and host["torch"] != refmanifest.CANONICAL_TORCH:
        host["torch_reason"] = reason
        host["deviations"] = refmanifest.deviations(host)
    if host["deviations"]:
        sys.exit(f"not the canonical environment: {host['deviations']}")
    commit = _clean_head()
    skip = getattr(port, "NOT_COMPUTABLE", {})
    order = [(role, split) for role in ROLES for split in port.SPLITS]
    todo = [rs for rs in order if rs not in skip]
    for split in port.SPLITS:
        port.load_split(split)   # inputs a port builds on first use exist before any worker starts
    if args.jobs > 1:
        done = _parallel(todo, args.jobs, args.resume)
    else:
        done, runs = {}, {}
        for role, split in todo:
            runs = runs if role in runs else {role: port.reference(ROLES[role])}
            done[(role, split)] = _ref_one(role, split, runs[role])
    entries = []
    for role, split in order:
        if (role, split) in skip:
            entries.append(refmanifest.not_computable(role=role, sample=SAMPLE, split=split, reason=skip[(role, split)]))
            print(f"{role} {split}: not computable: {skip[(role, split)]}", flush=True)
        else:
            entries.append(done[(role, split)])
    doc = refmanifest.build(port.PORT, commit, entries, host)
    doc["inputs"] = {split: port.load_split(split).describe() for split in port.SPLITS}
    doc["created"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


def device(args) -> None:
    for profile in args.profile or port.PROFILES:
        with port.device(profile) as run:
            for split in port.SPLITS:
                t0 = dt.datetime.now()
                _save(_dev_path(split, profile), run(port.load_split(split)))
                print(f"device {profile} {split}: {(dt.datetime.now() - t0).total_seconds():.1f}s", flush=True)
    score(args)


def score(_args) -> None:
    doc = json.loads(MANIFEST.read_text())
    problems = refmanifest.verify(doc, ROOT)
    overrides = _overrides()
    rows, out_rows = [], []
    for profile in port.PROFILES:
        for split in port.SPLITS:
            fp32 = refmanifest.ref_for(doc, ROOT, role="fp32", sample=SAMPLE, split=split)
            bf16 = refmanifest.ref_for(doc, ROOT, role="bf16", sample=SAMPLE, split=split)
            s = port.load_split(split)
            ref = load_file(str(_ref_path(split, "fp32"))) if fp32.status not in ("missing", "not_computable") else None
            dev_file = _dev_path(split, profile)
            dev = load_file(str(dev_file)) if dev_file.is_file() else None
            m_dev = port.metrics(dev, ref, s) if dev is not None and ref is not None else {}
            m_bf = port.metrics(load_file(str(_ref_path(split, "bf16"))), ref, s) \
                if ref is not None and bf16.status not in ("missing", "not_computable") else {}
            for metric in port.METRICS[split]:
                row = gates_v2.Row(f"{profile}:{split}.{metric}", metric, m_dev.get(metric), m_bf.get(metric),
                                   fp32, bf16)
                r = gates_v2.evaluate(row, overrides)
                rows.append(r)
                out_rows.append({"key": r.key, "profile": profile, "split": split, "metric": metric, "type": r.type,
                                 "device": row.device, "ref_bf16": row.ref_bf16, "d_device": r.d_device,
                                 "e_ref": r.e_ref, "bound": r.bound, "verdict": r.verdict, "reason": r.reason})
    gated = [r for r in rows if r.verdict != gates_v2.NOT_GATED]
    counts = {v: sum(r.verdict == v for r in rows) for v in
              (gates_v2.PASS, gates_v2.FAIL, gates_v2.INCONCLUSIVE, gates_v2.NO_DATA, gates_v2.NOT_GATED)}
    result = {"schema": "tt-med/gates-v2-result/v1", "port": port.PORT, "port_commit": _git("rev-parse", "HEAD"),
              "prereg": "tt-med docs/GATES_V2_PREREG.md (sha256 0c31c02723c235c715cc08d68c0540bd0c048b1862d6a9bab32d6a7d5c390d96)",
              "K": gates_v2.K, "floors": gates_v2.FLOORS, "overrides": overrides,
              "manifest": {"path": MANIFEST.relative_to(ROOT).as_posix(), "sha256": refmanifest.file_sha256(MANIFEST),
                           "problems": problems},
              "device_outputs": {f"{split}.{p}": refmanifest.file_sha256(_dev_path(split, p))
                                 for p in port.PROFILES for split in port.SPLITS if _dev_path(split, p).is_file()},
              "scored": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              "host": refmanifest.host_env(), "verdict": gates_v2.port_verdict(gated), "counts": counts,
              "rows": out_rows}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"{port.PORT}: v2 verdict {result['verdict']} {counts}")
    for r in out_rows:
        print(f"  {r['verdict']:12s} {r['key']}: {r['reason']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs")
    r.add_argument("--jobs", type=int, default=1, help="(role, split) references computed in parallel processes")
    r.add_argument("--resume", action="store_true", help="with --jobs: keep earlier outputs that match their entry")
    r.set_defaults(fn=refs)
    one = sub.add_parser("ref-one")
    one.add_argument("--role", choices=ROLES, required=True)
    one.add_argument("--split", choices=port.SPLITS, required=True)
    one.set_defaults(fn=ref_one)
    d = sub.add_parser("device")
    d.add_argument("--profile", action="append", choices=port.PROFILES)
    d.set_defaults(fn=device)
    sub.add_parser("score").set_defaults(fn=score)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
