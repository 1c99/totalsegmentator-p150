#!/usr/bin/env python3
"""Warm `POST /predict` timings of a running server: client wall time and the server's own timing_ms per stage.

    python tools/p150_served_bench.py --url http://127.0.0.1:20000 --warm 1 --iters 10 --out served.json [--variant V]

Sends the shipped sample CT; the first --warm requests are not timed. Standard library only.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
SAMPLE = ROOT / "code" / "tt_totalseg" / "samples" / "totalseg_s0802_ct_3mm.nii.gz"


def _stats(ms):
    if not ms:
        return None
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 3), "min_ms": round(min(ms), 3),
            "max_ms": round(max(ms), 3)}


def summarize(rows) -> dict:
    ok = [r for r in rows if r["status"] == 200]
    keys = sorted({k for r in ok for k, v in r["timing_ms"].items() if isinstance(v, (int, float))})
    return {"n_ok": len(ok), "n_errors": len(rows) - len(ok), "client_ms": _stats([r["client_ms"] for r in ok]),
            "server_timing_ms": {k: _stats([r["timing_ms"][k] for r in ok if k in r["timing_ms"]]) for k in keys}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--variant")
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from tt_totalseg.server.client import build_request, post
    body = build_request(SAMPLE, a.variant)
    rows = []
    for i in range(a.warm + a.iters):
        t0 = time.perf_counter()
        code, out = post(a.url, body)
        ms = (time.perf_counter() - t0) * 1000
        if i >= a.warm:
            rows.append({"status": code, "client_ms": ms, "timing_ms": out.get("timing_ms", {}),
                         "label_image_sha256": out.get("label_image_sha256"), "profile": out.get("profile"),
                         "variant": out.get("variant")})
    report = {"url": a.url, "input": SAMPLE.name, "warm": a.warm, "iters": a.iters, **summarize(rows), "requests": rows}
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("n_ok", "n_errors", "client_ms")}))
    return 0 if report["n_errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
