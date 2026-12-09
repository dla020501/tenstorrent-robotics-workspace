#!/bin/bash
set -eo pipefail
p_model=$1
p_chip=$2
here=/data/s2/minseok/fp32-nov29/vla-libero
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES="$p_chip" TT_METAL_VISIBLE_DEVICES="$p_chip" FP32_RUN="$here/$p_model-precision"
export PYTHONPATH="/data/s2/minseok/fp32-nov29/tasks:$PYTHONPATH"
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
exec flock "/tmp/ttrl-locks/chip$p_chip.lock" /workspace/workspace/.venv/bin/python -u "$here/low_bits.py" "$p_model"
