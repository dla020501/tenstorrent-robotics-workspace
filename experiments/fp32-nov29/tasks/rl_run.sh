#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES=23 TT_METAL_VISIBLE_DEVICES=23 FP32_RUN="$here/strict"
export PYTHONPATH="$here:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH" HF_HUB_OFFLINE=1 WANDB_MODE=offline
cd "$here/strict"
exec 9>/tmp/ttrl-locks/chip23.lock
flock 9
py=/workspace/workspace/.venv/bin/python
"$py" -u "$here/rl_features.py" >features.log 2>&1
"$py" -u "$here/rl_fp.py" >updates.log 2>&1
"$py" -u "$here/rl_fixed.py" >fixed.log 2>&1
