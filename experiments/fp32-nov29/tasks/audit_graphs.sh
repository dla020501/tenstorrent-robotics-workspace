#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/strict"
mkdir -p resident/{cache,tmp}
export TT_VISIBLE_DEVICES=10 TT_METAL_VISIBLE_DEVICES=10 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TMPDIR="$PWD/resident/tmp" TT_METAL_CACHE="$PWD/resident/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
flock -n /tmp/ttrl-locks/chip10.lock timeout 900 /opt/venvs/forge/bin/python -u "$here/audit_graphs.py" > audit_graphs.log 2>&1
