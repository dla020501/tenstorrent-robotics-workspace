#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work="$PWD"
source /data/s2/minseok/vla7/base_env.sh
cd "$work"
export PYTHONPATH="/data/s2/minseok/fp32-nov29/tasks:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH" FP32_RUN="$work/capture" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$work/capture"
taskset -c 48-51 timeout 85 /workspace/workspace/.venv/bin/python -u capture.py >capture.log 2>&1
