#!/bin/bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export HF_HUB_OFFLINE=1 WANDB_MODE=offline
cd "$dir"
exec taskset -c 42-49 /workspace/workspace/.venv/bin/python -u heldout_features.py
