#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 TT_METAL_CACHE="$PWD/cache-latest" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/new_wheel/site" TT_METAL_HOME="$PWD/new_wheel/site/ttnn" TT_METAL_RUNTIME_ROOT="$PWD/new_wheel/site/ttnn"
exec flock -w 140 /tmp/ttrl-locks/chip29.lock timeout 120 /opt/venvs/metal/bin/python -u "$@"
