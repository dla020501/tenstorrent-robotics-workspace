#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tmp
ulimit -c 0
export TT_VISIBLE_DEVICES=18 TT_METAL_VISIBLE_DEVICES=18 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TT_METAL_CACHE=/data/s2/minseok/fp32-nov29/tasks/act-full/cache
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
flock -n /tmp/ttrl-locks/chip18.lock timeout 1800 /opt/venvs/forge/bin/python -u act-kernel-probe.py > probe.log 2>&1
