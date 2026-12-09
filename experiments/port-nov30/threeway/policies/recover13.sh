#!/bin/bash
set -u
D=/data/s2/minseok/port-nov30/threeway/policies
cd "$D"
export EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$D/work/forge" TMPDIR="$D/work/tmp" FP32_RUN="$D/work" HF_HUB_OFFLINE=1 WANDB_MODE=offline
export PYTHONPATH="/data/s2/minseok/port-nov30/expert:/workspace/workspace/third_party/lerobot/src:/workspace/workspace"
env -u LD_LIBRARY_PATH flock -w 1600 /tmp/ttrl-locks/chip13.lock timeout -k 5 200 /opt/venvs/forge/bin/python -u smol_full.py native >logs/smol-native13 2>&1
env -u LD_LIBRARY_PATH flock -w 1600 /tmp/ttrl-locks/chip13.lock timeout -k 5 120 /opt/venvs/forge/bin/python -u octo_port.py full >logs/octo-full-port13 2>&1
env -u LD_LIBRARY_PATH flock -w 1600 /tmp/ttrl-locks/chip13.lock timeout -k 5 200 /opt/venvs/forge/bin/python -u smol_full.py port >logs/smol-port13 2>&1
