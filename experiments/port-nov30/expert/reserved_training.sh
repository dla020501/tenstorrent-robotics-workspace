#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
mkdir -p extended/cache extended/tmp
export TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TT_METAL_CACHE="$D/extended/cache" TMPDIR="$D/extended/tmp"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
cd extended
exec timeout 500 taskset -c 48-53 /opt/venvs/forge/bin/python -u "$D/extended_train.py" tt
