"""Input-limit requests against a running server, meant to run while a /predict holds the device: each must answer
400 from the header checks, and /health must answer, without waiting for the device.

  python tools/server_limits_probe.py --url http://127.0.0.1:20417 --out packaging/evidence/server_tt/limits_probe.json
"""
import argparse
import base64
import gzip
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "tt_totalseg" / "server"))
from smoke_test import http  # noqa: E402


def nifti_gz(shape, zooms, with_data=True) -> bytes:
    img = nib.Nifti1Image(np.zeros(shape if with_data else (1, 1, 1), np.int16), np.diag([*zooms, 1.0]))
    img.header.set_data_shape(shape)
    img.header.set_zooms(zooms)
    raw = img.header.binaryblock + b"\0" * 4 + (np.zeros(shape, np.int16).tobytes() if with_data else b"")
    return gzip.compress(raw)


CASES = {
    "spacing_100mm": ((16, 16, 16), (100.0, 100.0, 100.0), True, "voxel spacing"),
    "header_announces_512x512x2049": ((512, 512, 2049), (1.0, 1.0, 1.0), False, "TOTALSEG_MAX_INPUT_VOXELS"),
    "resampled_over_512x512x900": ((100, 100, 100), (30.0, 30.0, 30.0), True, "TOTALSEG_MAX_VOXELS"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:20417")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    base = a.url.rstrip("/")
    rows = {}
    t0 = time.perf_counter()
    code, health = http("GET", base + "/health", timeout=30)
    rows["health_during_predict"] = {"http": code, "status": health.get("status"), "busy": health.get("busy"),
                                     "seconds": round(time.perf_counter() - t0, 2)}
    for name, (shape, zooms, with_data, expect) in CASES.items():
        body = {"image": {"format": "nifti", "data": base64.b64encode(nifti_gz(shape, zooms, with_data)).decode()}}
        t0 = time.perf_counter()
        code, out = http("POST", base + "/predict", body, timeout=120)
        detail = str(out.get("detail", out))
        rows[name] = {"http": code, "detail": detail[:300], "seconds": round(time.perf_counter() - t0, 2),
                      "pass": code == 400 and expect in detail}
    ok = rows["health_during_predict"]["http"] == 200 and all(r["pass"] for k, r in rows.items() if k != "health_during_predict")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"url": base, "all_pass": ok, "requests": rows}, indent=1) + "\n")
    print(("PASS" if ok else "FAIL") + " limits probe " + json.dumps(rows))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
