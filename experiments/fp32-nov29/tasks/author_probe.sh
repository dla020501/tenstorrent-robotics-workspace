#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="/data/s2/minseok/vla7/rlpy:$PYTHONPATH" WANDB_MODE=offline HF_HUB_OFFLINE=1 TT_VISIBLE_DEVICES=10 TT_METAL_VISIBLE_DEVICES=10 OMP_NUM_THREADS=1
cd "$here/strict"
for p in RL4VLA VLA-RFT RLinf-VLA; do
 timeout 120 /workspace/workspace/.venv/bin/python -u "$here/author_probe.py" "$p" >"author-$p.log" 2>&1
done
