#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the six evaluation CTs (with their ground-truth masks) that the card's gate and held-out rows use, and
# check each CT's sha256. The shipped sample in code/tt_totalseg/samples/ needs no download.
#
#   bash code/scripts/fetch_samples.sh            # into ${TOTALSEG_SAMPLES:-$HOME/.cache/tt_totalseg/samples}/eval_cts
#
# Source: TotalSegmentator dataset v2.0.1 (https://zenodo.org/records/10047292), CC BY 4.0, read with HTTP range
# requests from the 23.6 GB zip (only the 6 subjects, about 0.4 GB). The subjects and splits are fixed by
# code/tt_totalseg/eval_splits.json. Needs python3 with `remotezip` and this repo's code/ importable.
# The eval scripts and test_e2e_device.py read them with TT_TOTALSEG_DATA set to the same directory.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${TOTALSEG_SAMPLES:-$HOME/.cache/tt_totalseg/samples}"
PY="${PYTHON:-python3}"
mkdir -p "$DEST"
TT_TOTALSEG_DATA="$DEST" PYTHONPATH="$HERE/..${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/fetch_eval_data.py"

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
fail=0
while read -r want sid; do
  got="$(sha "$DEST/eval_cts/$sid/ct.nii.gz")"
  if [ "$got" = "$want" ]; then echo "ok   $sid/ct.nii.gz"; else echo "FAIL $sid/ct.nii.gz sha256 $got != $want"; fail=1; fi
done <<'EOF'
35e3506c6ecb4b499e2376daf0e4eec5d24839e267b6aeb0f7434b5235fdfca3 s0235
4e83303ee732173c56087b82e35df53a4a78669e062b4dc3a40d91786c2c9a70 s0450
ce98ebd487bfc52dd8cb7595f6a84e8b48a579cfe6c592dc14cef9aefecfad1d s0735
b44a92728b4278eca77093cbda0c358d55964c693f15fe006f6a6fc9e480fe6c s0802
b4068e51b840a805c78a1d3ea4fc1be8bcee0716b9698b07f8c2bb4e508885d4 s0829
23a8f49f7b4c9736014d16de2fca003e43ee1bfa1d5f0db3022e8fffa5ee168b s1176
EOF
[ "$fail" = 0 ] && echo "all 6 CTs match" || { echo "sha256 mismatch" >&2; exit 1; }
