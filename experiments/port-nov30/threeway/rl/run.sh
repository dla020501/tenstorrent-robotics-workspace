#!/bin/bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
cd "$dir/device"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
export TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 EXPECTED_TT_NODE=21 EXPECTED_TT_WIDTH=8 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$dir/device/tmp" TT_METAL_CACHE="$dir/device/cache"
exec flock -w 1200 /tmp/ttrl-locks/chip29.lock taskset -c 49-52 /opt/venvs/forge/bin/python -u "$dir/$1" "${@:2}"
