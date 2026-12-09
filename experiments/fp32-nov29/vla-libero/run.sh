#!/bin/bash
set -eo pipefail
model_name=$1
model_chip=$2
export FP32_RUN="/data/s2/minseok/fp32-nov29/vla-libero/$model_name-run"
work_dir=/data/s2/minseok/fp32-nov29/vla-libero
study_root=/data/s2/minseok/vla7
source "$study_root/base_env.sh"
case "$model_name" in
    pi0_torch) source /workspace/workspace/outputs/tt_research_readiness/bundle.sh; export PYTHONPATH="$study_root/smolvision:/workspace/workspace:$PYTHONPATH";;
    *) export PYTHONPATH="$study_root/mergepy:$PYTHONPATH";;
esac
export PYTHONPATH="/data/s2/minseok/fp32-nov29/tasks:$PYTHONPATH"
export TT_VISIBLE_DEVICES="$model_chip" TT_METAL_VISIBLE_DEVICES="$model_chip" HF_HUB_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
exec flock -n "/tmp/ttrl-locks/chip$model_chip.lock" /workspace/workspace/.venv/bin/python -u "$work_dir/$model_name.py"
