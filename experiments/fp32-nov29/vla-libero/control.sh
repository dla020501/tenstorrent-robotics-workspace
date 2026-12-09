#!/bin/bash
set -eo pipefail
here=/data/s2/minseok/fp32-nov29/vla-libero
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="/data/s2/minseok/fp32-nov29/tasks:/data/s2/minseok/vla7/mergepy:$PYTHONPATH"
export HF_HUB_OFFLINE=1 WANDB_MODE=offline TT_VISIBLE_DEVICES=cpu-only TT_METAL_VISIBLE_DEVICES=cpu-only FP32_RUN="$here/adapter-control-run"
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
exec /workspace/workspace/.venv/bin/python -u "$here/adapter_tree_control.py"
