#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd); cd "$d"
export PYTHONPATH="$d/jax-standard:/data/s2/minseok/vla7/src/openpi/src:/data/s2/minseok/vla7/src/openpi/packages/openpi-client/src"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
taskset -c 50-63 /workspace/workspace/.venv/bin/python export_host_rng.py > export_host_rng.log 2>&1
unset PYTHONPATH
( export JAX_PLATFORMS=tt TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 EXPECT_NODE=13; flock -w 240 /tmp/ttrl-locks/chip13.lock timeout -k 5 100 /opt/venvs/forge/bin/python run_host_rng.py graph-host-rng-tt >graph-host-rng-tt.log 2>&1 ) &
chip=$!
taskset -c 50-63 /opt/venvs/forge/bin/python run_host_rng.py graph-host-rng-cpu >graph-host-rng-cpu.log 2>&1
wait "$chip"
