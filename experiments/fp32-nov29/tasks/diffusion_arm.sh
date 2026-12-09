#!/bin/bash
set -eu
arm=$1;chip=$2
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES="$chip" TT_METAL_VISIBLE_DEVICES="$chip" FP32_RUN="$here/diffusion-$arm-run" POLICY_ARM="$arm"
export PYTHONPATH="$here:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH" HF_HUB_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$FP32_RUN";cd "$FP32_RUN"
flock -n "/tmp/ttrl-locks/chip$chip.lock" /workspace/workspace/.venv/bin/python -u "$here/diffusion_one.py" diffusion "$arm" > app.log 2>&1
