#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TT_VISIBLE_DEVICES=15 TT_METAL_VISIBLE_DEVICES=15 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/data/s2/minseok/fp32-nov29/kernel-survey/reduction/wheel082
export TT_METAL_HOME="$PYTHONPATH/ttnn" TT_METAL_RUNTIME_ROOT="$PYTHONPATH/ttnn" TT_METAL_CACHE="$PWD/cache"
exec flock -w 60 /tmp/ttrl-locks/chip15.lock taskset -c 0-3 /opt/venvs/metal/bin/python -u bench.py --openvla /data/s2/minseok/fp32-nov29/openvla "$@"
