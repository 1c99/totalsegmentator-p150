#!/usr/bin/env bash
# Run eval_variants.py for each "<variant> <data>" line on stdin, logging to eval/logs/eval_<variant>.log.
set -u
cd "$(dirname "$0")/../.."
while read -r variant data; do
  [ -z "$variant" ] && continue
  log=eval/logs/eval_$(echo "$variant" | tr '/:' '__').log
  .venv/bin/python code/scripts/eval_variants.py --variant "$variant" --data "${data:-ct}" --split all > "$log" 2>&1
  echo "$variant exit $? ($log)"
done
