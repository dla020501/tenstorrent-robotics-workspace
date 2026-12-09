#!/bin/bash
set -eu
cd "$(dirname "$0")"
dir=pilots/"$2"/"$3"-runtime
mkdir -p "$dir/tmp" "$dir/cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_VISIBLE_DEVICES="${CHIP:-19}" TT_METAL_VISIBLE_DEVICES="${CHIP:-19}" TMPDIR="$PWD/$dir/tmp" TT_METAL_CACHE="$PWD/$dir/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
exec /opt/venvs/forge/bin/python -u "$@"
