#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES=20 TT_METAL_VISIBLE_DEVICES=20 FP32_RUN="$here/strict/roll-worker"
export PYTHONPATH="$here:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH" HF_HUB_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$FP32_RUN"/{tmp,cache}
cd "$here/strict"
exec 9>/tmp/ttrl-locks/chip20.lock
flock -n 9
/workspace/workspace/.venv/bin/python -u "$here/rl_eval.py" both >eval.log 2>&1
