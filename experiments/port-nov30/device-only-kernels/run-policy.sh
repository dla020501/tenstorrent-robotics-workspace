#!/bin/bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
model=$1
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH" FP32_RUN="$dir/runtime/$model-policy"
export TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 HF_HUB_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
exec /workspace/workspace/.venv/bin/python -u "$dir/policy_train.py" "$model"
