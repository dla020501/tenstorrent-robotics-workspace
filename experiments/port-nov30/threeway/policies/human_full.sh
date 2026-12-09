#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
D="$PWD"
(source /data/s2/minseok/vla7/base_env.sh; cd "$D"; export PYTHONPATH="/data/s2/minseok/port-nov30/regression:/data/s2/minseok/port-nov30/regression/vendor:/data/s2/minseok/vla7/py:$PYTHONPATH"; /workspace/workspace/.venv/bin/python -u human_input.py > logs/human-full-input 2>&1)
export EXPECTED_TT_NODE=21 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$D/work/forge" TMPDIR="$D/work/tmp"
for arm in cpu port native; do
  env -u LD_LIBRARY_PATH flock -w 150 /tmp/ttrl-locks/chip21.lock timeout -k 3 200 /opt/venvs/forge/bin/python -u human_full.py "$arm" > "logs/human-full-$arm" 2>&1
done
