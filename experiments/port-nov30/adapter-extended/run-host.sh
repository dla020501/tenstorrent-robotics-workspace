#!/bin/bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="$dir:/data/s2/minseok/fp32-nov29/tasks:/data/s2/minseok/vla7/mergepy:$PYTHONPATH" FP32_RUN="$dir/work" HF_HUB_OFFLINE=1
cd "$dir"
exec /workspace/workspace/.venv/bin/python -u "$@"
