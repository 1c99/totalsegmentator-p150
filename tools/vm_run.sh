#!/usr/bin/env bash
# Run a command inside the ttsim VM with this repo's code/ and .vm-site on PYTHONPATH, from code/.
#   tools/vm_run.sh python -m pytest tt_totalseg/tests/test_ops_device.py
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="${TT_SIM_BIN:-$ROOT/../../env/sim-arm64/bin}:$PATH"
printf -v CMD '%q ' "$@"
exec limactl shell ttsim-arm64 bash -lc "source ~/ttsim-env.sh; export TT_LOGGER_LEVEL=\${TT_LOGGER_LEVEL:-error}; \
export PYTHONPATH=$ROOT/code:$ROOT/.vm-site:\$PYTHONPATH:$ROOT/.vm-site-server; \
cd $ROOT/code; $CMD"
