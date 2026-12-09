#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p tmp cache
ulimit -c 0
export TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
flock -n /tmp/ttrl-locks/chip17.lock timeout 420 /opt/venvs/forge/bin/python -u probe.py > run.log 2>&1
