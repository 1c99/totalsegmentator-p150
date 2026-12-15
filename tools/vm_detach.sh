#!/usr/bin/env bash
# Like vm_run.sh, but detached inside the VM (survives a lost agent session). Writes <log> and, on exit,
# <log>.exit holding the exit status. A log without its .exit file is a run in flight or a dead one.
#   tools/vm_detach.sh eval/logs/sim/x.log python -m tt_totalseg.tests.test_pcc_device ...
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/$1"; shift
mkdir -p "$(dirname "$LOG")"; rm -f "$LOG.exit"
printf -v CMD '%q ' "$@"
export PATH="${TT_SIM_BIN:-$ROOT/../../env/sim-arm64/bin}:$PATH"
limactl shell ttsim-arm64 bash -lc "setsid nohup bash -c 'source ~/ttsim-env.sh; export TT_LOGGER_LEVEL=\${TT_LOGGER_LEVEL:-error}; \
export PYTHONPATH=$ROOT/code:$ROOT/.vm-site:\$PYTHONPATH:$ROOT/.vm-site-server; \
cd $ROOT/code; $CMD > $LOG 2>&1; echo \$? > $LOG.exit' > /dev/null 2>&1 < /dev/null & echo launched \$!"
