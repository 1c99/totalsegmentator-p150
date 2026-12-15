#!/usr/bin/env bash
# Runs the jobs of a queue file through tools/vm_detach.sh, at most MAX at once (minus one while the tt server runs).
# Resumable: a job whose log has a .exit file is done; a log without one is in flight. Lines: <log> <command...>
#   tools/sim_queue.sh tools/sim_queue.txt
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
Q="$1"; MAX="${MAX:-3}"
while true; do
  inflight=0; pending=()
  while read -r log cmd; do
    [[ -z "$log" || "$log" == \#* ]] && continue
    if [[ -f "$log.exit" ]]; then continue; elif [[ -f "$log" ]]; then inflight=$((inflight+1)); else pending+=("$log $cmd"); fi
  done < "$Q"
  srv=0; [[ -f packaging/evidence/server_tt/server.log && ! -f packaging/evidence/server_tt/server.log.exit ]] && srv=1
  [[ ${#pending[@]} -eq 0 && $inflight -eq 0 ]] && { echo "queue empty"; exit 0; }
  for job in ${pending[@]+"${pending[@]}"}; do
    (( inflight + srv < MAX )) || break
    read -r log cmd <<<"$job"
    echo "$(date -u +%FT%TZ) launch $log"; tools/vm_detach.sh "$log" env FIN1027=totalsegmentator-p150 $cmd
    inflight=$((inflight+1))
  done
  sleep 30
done
