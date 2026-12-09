#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
export PYTHONPATH="$PWD/work/jaxdeps:/data/s2/minseok/vla7/src/octo" OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ $1 = port ]]; then
  export EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 TT_METAL_CACHE="$PWD/work/forge" TMPDIR="$PWD/work/octo-rollout-port-$$"
  mkdir -p "$TMPDIR"
  flock -w 1500 /tmp/ttrl-locks/chip13.lock taskset -c 48-55 /opt/venvs/blacksmith/bin/python -u octo_closed_loop.py port > logs/octo-rollout-port 2>&1
else
  taskset -c 48-55 /opt/venvs/blacksmith/bin/python -u octo_closed_loop.py cpu > logs/octo-rollout-cpu 2>&1
fi
