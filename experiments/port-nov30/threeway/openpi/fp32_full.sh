#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd);cd "$d"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
( export PYTHONPATH="$d/jax-standard:/data/s2/minseok/vla7/src/openpi/src:/data/s2/minseok/vla7/src/openpi/packages/openpi-client/src"; taskset -c 48-63 /workspace/workspace/.venv/bin/python export_fp32.py >export_fp32.log 2>&1 ) &
pid=$!
while [[ ! -f pi0-fp32-inputs.json ]]; do if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; exit 2; fi; sleep 1; done
( export JAX_PLATFORMS=tt TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 EXPECT_NODE=13; flock -w 850 /tmp/ttrl-locks/chip13.lock timeout -k 5 100 /opt/venvs/forge/bin/python run_fp32.py graph-fp32-tt >graph-fp32-tt.log 2>&1 ) &
chip=$!
taskset -c 48-63 /opt/venvs/forge/bin/python run_fp32.py graph-fp32-cpu >graph-fp32-cpu.log 2>&1
wait "$pid";wait "$chip"
