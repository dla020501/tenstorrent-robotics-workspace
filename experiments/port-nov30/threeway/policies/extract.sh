#!/bin/bash
set -eu
policy=$1
out=/data/s2/minseok/port-nov30/threeway/policies
g=/data/s2/minseok/port-nov30/regression
e=/data/s2/minseok/port-nov30/expert
source /data/s2/minseok/vla7/base_env.sh
export FP32_RUN="$out/work" HF_HUB_OFFLINE=1 WANDB_MODE=offline
case "$policy" in
  divla|dexvla) export PYTHONPATH="$g:$g/vendor:/data/s2/minseok/vla7/dexpy:$PYTHONPATH";;
  humanvla|edgevla) export PYTHONPATH="$g:$g/vendor:/data/s2/minseok/vla7/py:$PYTHONPATH";;
  dreamvla) export PYTHONPATH="$e:$PYTHONPATH";;
esac
exec /workspace/workspace/.venv/bin/python -u "$out/capture.py" "$policy"
