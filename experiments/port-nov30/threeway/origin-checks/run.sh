#!/usr/bin/env bash
set -e
out=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export HF_HUB_OFFLINE=1 WANDB_MODE=offline CUDA_VISIBLE_DEVICES=""
case "$1" in
    dex|train-help|divla-entry|dexvla-entry) export PYTHONPATH="/data/s2/minseok/vla7/dexpy:$PYTHONPATH";;
esac
if [[ $1 == *-entry ]]; then
    exec /workspace/workspace/.venv/bin/python "$out/author_entry.py" "${1%-entry}"
fi
if [[ $1 == train-help ]]; then
    cd /data/s2/minseok/vla7/src/DexVLA
    export PYTHONPATH="$PWD/policy_heads:$PYTHONPATH"
    exec /workspace/workspace/.venv/bin/python train_vla.py --help
fi
exec /workspace/workspace/.venv/bin/python -u "$out/author_cpu.py" "$1"
