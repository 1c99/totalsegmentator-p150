#!/usr/bin/env bash
# Upstream CLI parity for the variant pipeline, one variant per line: <variant> <image>
set -u
cd "$(dirname "$0")/../.."
D=${TT_TOTALSEG_DATA:-$(cd ../.. && pwd)/data/totalsegmentator-p150}
while read -r variant image; do
  [ -z "$variant" ] && continue
  log=eval/logs/parity_$(echo "$variant" | tr '/:' '__').log
  .venv/bin/python code/scripts/check_variant_vs_upstream.py --variant "$variant" --image "${image/\$D/$D}" > "$log" 2>&1
  echo "$variant exit $? ($log)"
done
