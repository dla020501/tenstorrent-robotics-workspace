#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=/data/s2/minseok/vla7/src/openpi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
if [[ "$1" == jax-cpu ]]; then py=/workspace/workspace/.venv/bin/python; deps=standard; export JAX_PLATFORMS=cpu; elif [[ "$1" == jax-tt ]]; then py=/opt/venvs/forge/bin/python; deps=forge; export JAX_PLATFORMS=cpu,tt TT_VISIBLE_DEVICES=5 TT_METAL_VISIBLE_DEVICES=5; else py=/opt/venvs/forge/bin/python; deps=forge; export JAX_PLATFORMS=cpu; fi
export PYTHONPATH="$here/jax-$deps:$repo/src:$repo/packages/openpi-client/src"
cd "$here"
if [[ "$1" == jax-tt ]]; then exec flock -w 1200 /tmp/ttrl-locks/chip5.lock taskset -c 42-49 "$py" -u jax_model.py "$1"; else exec taskset -c 50-63 "$py" -u jax_model.py "$1"; fi
