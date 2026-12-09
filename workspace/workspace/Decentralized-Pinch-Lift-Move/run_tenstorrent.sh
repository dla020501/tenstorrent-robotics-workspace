#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$TASK_ROOT"
if [[ ! -x .venv-tt/bin/python ]]; then
    printf '%s\n' 'Run ./setup_tenstorrent.sh first.' >&2
    exit 1
fi
if [[ "${1:-}" == "web" ]]; then
    shift
    exec .venv-tt/bin/python -m uvicorn decplm_mujoco.web.app:app --host 0.0.0.0 --port 8000 "$@"
fi
TASK_BACKEND=ttnn
TASK_ARGS=("$@")
for ((i=0; i<${#TASK_ARGS[@]}; i++)); do
    if [[ "${TASK_ARGS[i]}" == --backend && $((i+1)) -lt ${#TASK_ARGS[@]} ]]; then TASK_BACKEND="${TASK_ARGS[i+1]}"; fi
    if [[ "${TASK_ARGS[i]}" == --backend=* ]]; then TASK_BACKEND="${TASK_ARGS[i]#--backend=}"; fi
done
if [[ "$TASK_BACKEND" == tt-xla ]]; then
    export PYTHONPATH="$TASK_ROOT:$TASK_ROOT/.venv-tt/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
    export PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
    exec /opt/venvs/forge/bin/python -u -m decplm_mujoco.cli "$@"
fi
exec .venv-tt/bin/python -u -m decplm_mujoco.cli "$@"
