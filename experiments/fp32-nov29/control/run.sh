#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tmp cache
export TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TT_VISIBLE_DEVICES=15 TT_METAL_VISIBLE_DEVICES=15 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
flock -n /tmp/ttrl-locks/chip15.lock timeout 360 /opt/venvs/forge/bin/python -u control.py > run.log 2>&1
