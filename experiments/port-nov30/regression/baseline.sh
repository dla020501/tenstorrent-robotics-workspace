#!/bin/bash
set -eu
w=$(cd "$(dirname "$0")" && pwd)
name=$1
source /data/s2/minseok/vla7/base_env.sh
case "$name" in
  edge*) scope=py;args=(edge_roll.py "${name#edge-}" cpu);;
  dexvla|divla) scope=dexpy;args=(dex_transfer.py "$name");;
esac
export FP32_RUN="$w/roll-$name" HF_HUB_OFFLINE=1 WANDB_MODE=offline PYTHONPATH="$w:$w/vendor:/data/s2/minseok/vla7/$scope:$PYTHONPATH"
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
exec /workspace/workspace/.venv/bin/python -u "$w/${args[0]}" "${args[@]:1}" >"$w/logs/roll-$name.log" 2>&1
