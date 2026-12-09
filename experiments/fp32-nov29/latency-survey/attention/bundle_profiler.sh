#!/bin/bash
set -eu
cd "$(dirname "$0")"
study="$PWD"
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export TT_METAL_PROFILER_DIR="$study/bundle-profiles/S$1" TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_PROFILER_DIR"
exec flock -w 100 /tmp/ttrl-locks/chip29.lock timeout 100 taskset -c 56-59 /workspace/workspace/.venv/bin/python -u bench.py --profile --lengths "$1"
