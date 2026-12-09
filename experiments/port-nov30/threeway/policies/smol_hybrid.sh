#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
export EXPECTED_TT_NODE=21 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$PWD/work/forge" TMPDIR="$PWD/work/tmp" FP32_RUN="$PWD/work" HF_HUB_OFFLINE=1 WANDB_MODE=offline
export PYTHONPATH="/data/s2/minseok/port-nov30/expert:/workspace/workspace/third_party/lerobot/src:/workspace/workspace"
env -u LD_LIBRARY_PATH flock -w 300 /tmp/ttrl-locks/chip21.lock timeout -k 3 180 /opt/venvs/forge/bin/python -u smol_full.py port > logs/smol-port21 2>&1
