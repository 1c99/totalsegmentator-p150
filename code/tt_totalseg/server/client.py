#!/usr/bin/env python3
"""Build (and optionally send) a `POST /predict` request for totalsegmentator-p150. Standard library only.

    python3 code/tt_totalseg/server/client.py code/tt_totalseg/samples/totalseg_s0802_ct_3mm.nii.gz --out req.json
    curl -s localhost:20000/predict -H 'Content-Type: application/json' -d @req.json

    # send it, print the summary and write the label map
    python3 code/tt_totalseg/server/client.py ct.nii.gz --variant total_v3/fast --url http://127.0.0.1:20000 \
        --save-seg seg.nii.gz
"""
import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def build_request(path, variant=None, return_segmentation=True):
    body = {"image": {"format": "nifti", "data": base64.b64encode(Path(path).read_bytes()).decode("ascii")}}
    if variant:
        body["variant"] = variant
    if not return_segmentation:
        body["return_segmentation"] = False
    return body


def post(url, body, timeout=7200.0):
    req = urllib.request.Request(url.rstrip("/") + "/predict", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image", help=".nii or .nii.gz file")
    ap.add_argument("--variant", help="registry key, e.g. total/fast, total_v3/fast:small (default: the server's)")
    ap.add_argument("--no-segmentation", action="store_true", help="ask for counts and checksums only")
    ap.add_argument("--out", help="write the request JSON here instead of sending it")
    ap.add_argument("--url", help="send to this server and print the response summary")
    ap.add_argument("--save-seg", help="with --url: write the returned label map (.nii.gz)")
    a = ap.parse_args(argv)
    body = build_request(a.image, a.variant, not a.no_segmentation)
    if a.out:
        Path(a.out).write_text(json.dumps(body))
    if not a.url:
        if not a.out:
            print(json.dumps(body))
        return 0
    code, out = post(a.url, body)
    seg = out.pop("segmentation", None)
    print(json.dumps({"status": code, **out}, indent=1))
    if a.save_seg and seg:
        Path(a.save_seg).write_bytes(base64.b64decode(seg["data"]))
    return 0 if code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
