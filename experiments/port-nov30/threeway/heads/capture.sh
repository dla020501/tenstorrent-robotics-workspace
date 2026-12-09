#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="/data/s2/minseok/vla7/mergepy:$PYTHONPATH" HF_HUB_OFFLINE=1 FP32_RUN="$here/run-$1"
mkdir -p "$FP32_RUN"
exec taskset -c "$2" /workspace/workspace/.venv/bin/python -u "$here/capture.py" "$1"
