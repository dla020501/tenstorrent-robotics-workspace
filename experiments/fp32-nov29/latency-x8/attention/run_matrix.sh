#!/bin/bash
set -eu
cd "$(dirname "$0")"
wheel="${ATTN_WHEEL_DIR:-/data/s2/minseok/fp32-nov29/kernel-survey/training/new_wheel/site}"
export PYTHONPATH="$wheel" TT_METAL_HOME="$wheel/ttnn" TT_METAL_RUNTIME_ROOT="$wheel/ttnn" TT_METAL_CACHE="$PWD/cache"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_PROC_BIND=false
unset TT_METAL_DEVICE_PROFILER
mkdir -p "$TT_METAL_CACHE" /tmp/ttrl-locks
for trial in A1-x8 B1-x1 B2-x1 A2-x8; do
    if [[ $trial == *x8 ]]; then
        selector=29; minor=21; bdf=0000:c6:00.0; upstream=0000:c0:01.6; width=8
    else
        selector=27; minor=19; bdf=0000:c4:00.0; upstream=0000:c0:01.4; width=1
    fi
    export TT_VISIBLE_DEVICES="$selector" TT_METAL_VISIBLE_DEVICES="$selector"
    mkdir -p "$trial"
    flock -w 180 "/tmp/ttrl-locks/chip$selector.lock" timeout 300 taskset -c 56-59 /opt/venvs/metal/bin/python -u verified_run.py --trial "$trial" --selector "$selector" --minor "$minor" --width "$width" --bdf "$bdf" --upstream-bdf "$upstream" > "$trial/bench.log" 2>&1
    echo "Finished $trial"
done
