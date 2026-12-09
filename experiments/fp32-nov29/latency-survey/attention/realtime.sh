#!/bin/bash
set -eu
cd "$(dirname "$0")"
wheel="${ATTN_WHEEL_DIR:-/data/s2/minseok/fp32-nov29/kernel-survey/training/new_wheel/site}"
export PYTHONPATH="$wheel" TT_METAL_HOME="$wheel/ttnn" TT_METAL_RUNTIME_ROOT="$wheel/ttnn" TT_METAL_CACHE="$PWD/cache"
export TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset TT_METAL_DEVICE_PROFILER
exec flock -w 100 /tmp/ttrl-locks/chip29.lock timeout 90 taskset -c 56-59 /opt/venvs/metal/bin/python -u realtime.py
