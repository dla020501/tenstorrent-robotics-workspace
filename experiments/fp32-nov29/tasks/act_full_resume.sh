#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/act-full"
export TT_VISIBLE_DEVICES=18 TT_METAL_VISIBLE_DEVICES=18 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
flock -n /tmp/ttrl-locks/chip18.lock timeout 2400 /opt/venvs/forge/bin/python -u "$here/act_full_resume.py" > evaluation.log 2>&1
