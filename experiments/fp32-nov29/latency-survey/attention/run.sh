#!/bin/bash
set -eu
cd "$(dirname "$0")"
wheel="${ATTN_WHEEL_DIR:-/data/s2/minseok/fp32-nov29/kernel-survey/training/new_wheel/site}"
export PYTHONPATH="$wheel" TT_METAL_HOME="$wheel/ttnn" TT_METAL_RUNTIME_ROOT="$wheel/ttnn" TT_METAL_CACHE="$PWD/cache"
export TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export OMP_PROC_BIND=false
mkdir -p "$TT_METAL_CACHE"
if [[ "${1:-}" == --profile ]]; then
 if [[ "${2:-}" != --lengths || -z "${3:-}" ]]; then exit 1; fi
 export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR="$PWD/profiles/S$3" TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
 mkdir -p "$TT_METAL_PROFILER_DIR"
else
 unset TT_METAL_DEVICE_PROFILER
fi
exec flock -w 120 /tmp/ttrl-locks/chip29.lock timeout 450 taskset -c 56-59 /opt/venvs/metal/bin/python -u bench.py "$@"
