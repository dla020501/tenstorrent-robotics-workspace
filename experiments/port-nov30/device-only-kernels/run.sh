#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
cd "$base/runtime"
mkdir -p cache tmp
export TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8
export PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
exec /opt/venvs/forge/bin/python -u "$@"
