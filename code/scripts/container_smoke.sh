#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# container_smoke.sh: end-to-end check of the BUILT totalsegmentator-p150 container package on one p150.
#
#   tt-model package --container tt-model.yaml --out <dir>
#   bash code/scripts/container_smoke.sh <dir>/totalsegmentator-p150 [port] [--profile fast|accurate] [--log-dir DIR]
#
# One run covers one serve profile (run it for fast and for accurate; with no --profile the package default is used):
#   1. `tt-model serve` starts the container and returns when the server is ready;
#   2. GET /info is saved;
#   3. code/tt_totalseg/server/smoke_test.py runs against it with --expect-backend tt: PASS needs /health ok, the tt
#      backend and the served profile in /info, POST /predict of the shipped sample CT with every documented key and
#      within its gate of the stored fp32 CPU reference, and 400 for a malformed request;
#   4. whatever happened, the container log is saved and the container is stopped with `tt-model stop` (SIGTERM and
#      a grace period, so the device is closed cleanly; never `docker kill`).
# A container that already exists under the package's name is not ours: the script refuses to start and leaves it
# alone.
#
# Exit status: the smoke test's (0 = PASS, 1 = FAIL); 1 when serving fails or the container already exists;
# 2 for a usage error or a missing manifest.
#
# Evidence goes to --log-dir (default: logs/smoke/ at the repo root; $TMPDIR when that is not writable), one set of
# files per run named <package>-<profile>-<UTC stamp>:
#   .info.json       /info right after the server came up
#   .smoke.json      the smoke test's verdict and /predict body (path overridable with SMOKE_OUT)
#   .container.log   the full container log, including the shutdown
#   .result.json     package, profile, port, exit status, start and end time
set -u

say() { echo "container_smoke.sh: $*" >&2; }
usage() { echo "usage: container_smoke.sh <staged package dir> [port] [--profile NAME] [--log-dir DIR]" >&2; }

# ---- arguments ---------------------------------------------------------------------------------------------------
profile="" log_dir="" args=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --profile|--log-dir)
      [ $# -ge 2 ] || { usage; exit 2; }
      if [ "$1" = --profile ]; then profile="$2"; else log_dir="$2"; fi
      shift 2 ;;
    --profile=*) profile="${1#*=}"; shift ;;
    --log-dir=*) log_dir="${1#*=}"; shift ;;
    -*) say "unknown option $1"; usage; exit 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
case ${#args[@]} in 1|2) ;; *) usage; exit 2 ;; esac
pkg_dir="${args[0]}"
port="${args[1]:-20000}"
manifest="$pkg_dir/tt_kernel_manifest.json"
[ -f "$manifest" ] || { say "no $manifest (build the package with tt-model package first)"; exit 2; }
scripts="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$scripts/../.." && pwd)"
profile_opt=()
[ -z "$profile" ] || profile_opt=(--profile "$profile")

# ---- which container this run owns ---------------------------------------------------------------------------------
# tt-model names it tt-model-<package>-<profile>, the profile being --profile, else default_profile, else the first
# serve profile.
names="$(python3 - "$manifest" "$profile" <<'PY'
import json, sys
manifest, wanted = json.load(open(sys.argv[1])), sys.argv[2]
box = manifest.get("container") or {}
first = (box.get("serve_profiles") or [{}])[0].get("name")
print(manifest.get("name") or "model", wanted or box.get("default_profile") or first or "default")
PY
)" || { say "cannot parse $manifest"; exit 2; }
read -r package served_profile <<<"$names"
[ -n "${package:-}" ] || { say "no package name in $manifest"; exit 2; }
container="tt-model-$package-$served_profile"

# ---- evidence files ------------------------------------------------------------------------------------------------
[ -n "$log_dir" ] || log_dir="$repo/logs/smoke"
if ! { mkdir -p "$log_dir" 2>/dev/null && [ -w "$log_dir" ]; }; then
  say "$log_dir is not writable; writing the evidence to ${TMPDIR:-/tmp}"
  log_dir="${TMPDIR:-/tmp}"
fi
log_dir="$(cd "$log_dir" && pwd)"
t0="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
stem="$log_dir/$package-$served_profile-$(date -u +%Y%m%dT%H%M%SZ)"
smoke_json="${SMOKE_OUT:-$stem.smoke.json}"

# ---- teardown, run exactly once on any exit --------------------------------------------------------------------
served=0   # set once `tt-model serve` has been started by this run
child=""   # the step running now, so a signal can end it
finished=0
write_result() {
  python3 - "$stem.result.json" "$package" "$served_profile" "$port" "$1" "$t0" "$container" "$manifest" <<'PY'
import datetime, json, sys
path, package, profile, port, rc, t0, container, manifest = sys.argv[1:]
json.dump({"bundle": package, "profile": profile, "port": int(port) if port.isdigit() else port, "rc": int(rc),
           "result": "PASS" if rc == "0" else "FAIL", "started": t0,
           "ended": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "container": container, "manifest": manifest}, open(path, "w"), indent=1)
PY
}
teardown() {
  local rc=$?
  [ "$finished" = 0 ] || return
  finished=1
  if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; fi
  if [ "$served" = 1 ]; then
    # Follow the log while the container shuts down: it disappears with the container.
    local follower=""
    if docker inspect "$container" >/dev/null 2>&1; then
      docker logs --follow "$container" >"$stem.container.log" 2>&1 &
      follower=$!
    else
      tt-model logs ${profile_opt[@]+"${profile_opt[@]}"} "$manifest" >"$stem.container.log" 2>&1 || true
    fi
    tt-model stop ${profile_opt[@]+"${profile_opt[@]}"} "$manifest" || true
    if [ -n "$follower" ]; then
      local i
      for i in $(seq 30); do kill -0 "$follower" 2>/dev/null || break; sleep 1; done
      kill "$follower" 2>/dev/null
      wait "$follower" 2>/dev/null
    fi
  fi
  write_result "$rc"
  say "exit $rc; evidence: $stem.*"
}
trap teardown EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Run one step in the background and wait for it: bash runs a trap only between commands, so a foreground step
# would keep a TERM (e.g. from a timeout wrapper) waiting until that step ends.
run() {
  "$@" &
  child=$!
  wait "$child"
  local rc=$?
  child=""
  return "$rc"
}

get_json() {  # get_json URL FILE: one GET, 30 s timeout, body to FILE
  python3 - "$1" "$2" <<'PY'
import sys, urllib.request
url, out = sys.argv[1:]
try:
    body = urllib.request.urlopen(url, timeout=30).read()
except Exception as exc:  # noqa: BLE001 -- the smoke test reports the server state in detail
    sys.exit(f"container_smoke.sh: GET {url}: {exc}")
open(out, "wb").write(body)
PY
}

# ---- the run -------------------------------------------------------------------------------------------------------
if docker inspect "$container" >/dev/null 2>&1; then
  say "a container named $container already exists; not touching it (stop it first)"
  exit 1
fi
served=1
# Options go before the manifest: tt-model passes anything after it through to the container.
run tt-model serve --port "$port" ${profile_opt[@]+"${profile_opt[@]}"} "$manifest" || exit 1
run get_json "http://127.0.0.1:$port/info" "$stem.info.json"
# One whole CT on the device: the wait matches the smoke test's own HTTP timeout.
run python3 "$repo/code/tt_totalseg/server/smoke_test.py" --url "http://127.0.0.1:$port" --wait 1800 \
  --manifest "$manifest" ${profile_opt[@]+"${profile_opt[@]}"} --expect-backend tt --out "$smoke_json"
