#!/usr/bin/env bash
# Waits until /health reports "ok" (warm-up done; smoke_test --wait then sends its /predict at once), gives that
# /predict 120 s to take the device, then runs tools/server_limits_probe.py. The server's access log orders the
# probe's 400s before the smoke /predict's 200, which shows they were answered while the device was busy.
#   tools/limits_probe_when_busy.sh <url> <out.json>
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
until python -c "import json,sys,urllib.request; sys.exit(0 if json.load(urllib.request.urlopen('$1/health', timeout=10)).get('status') == 'ok' else 1)" 2>/dev/null; do sleep 20; done
date -u +%FT%TZ; echo "health ok; waiting 120 s for the smoke /predict to hold the device"
sleep 120
date -u +%FT%TZ
python "$ROOT/tools/server_limits_probe.py" --url "$1" --out "$2"
