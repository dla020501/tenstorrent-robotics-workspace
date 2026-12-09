#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs ir tmp cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_VISIBLE_DEVICES=19 TT_METAL_VISIBLE_DEVICES=19 TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
backend="$1"
if [ "$backend" = tt ]; then
    exec 9>/tmp/ttrl-locks/chip19.lock
    flock -n 9
fi
shift
if [ "$#" -eq 0 ]; then set -- vector dot_primitive native; fi
for form in "$@"; do
    for batch in 1 4; do
        tag="${form}_${backend}_b${batch}"
        timeout 150 taskset -c 40-43 /opt/venvs/forge/bin/python -u policy_latency.py "$backend" "$form" "$batch" >"logs/$tag.log" 2>&1
    done
done
