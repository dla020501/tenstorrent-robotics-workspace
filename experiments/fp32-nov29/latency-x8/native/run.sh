#!/bin/bash
set -eu
cd "$(dirname "$0")"
wheel=/data/s2/minseok/fp32-nov29/kernel-survey/reduction/wheel082
export PYTHONPATH="$wheel" TT_METAL_HOME="$wheel/ttnn" TT_METAL_RUNTIME_ROOT="$wheel/ttnn"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TT_VISIBLE_DEVICES="$1" TT_METAL_VISIBLE_DEVICES="$1" EXPECTED_TT_NODE="$2" EXPECTED_TT_WIDTH="$3"
shift 3
export TT_METAL_CACHE="$PWD/cache-$EXPECTED_TT_NODE"
exec flock -w 90 "/tmp/ttrl-locks/chip$TT_VISIBLE_DEVICES.lock" taskset -c 0-3 /opt/venvs/metal/bin/python -u "$@"
