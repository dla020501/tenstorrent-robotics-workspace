#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd);cd "$d"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$d/jax-standard:/data/s2/minseok/vla7/src/openpi/src:/data/s2/minseok/vla7/src/openpi/packages/openpi-client/src"
exec taskset -c "$2" /workspace/workspace/.venv/bin/python -u closed_loop.py "$1"
