#!/bin/bash
set -eu
D=/data/s2/minseok/port-nov30/threeway/policies
source /data/s2/minseok/vla7/base_env.sh
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export PYTHONPATH="/data/s2/minseok/port-nov30/expert:/workspace/workspace/third_party/lerobot/src:/workspace/workspace"
export EXPECTED_TT_NODE=29 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$D/work/forge" TMPDIR="$D/work/tmp" FP32_RUN="$D/work" HF_HUB_OFFLINE=1 WANDB_MODE=offline
cd "$D"
env -u TT_METAL_HOME -u TT_METAL_RUNTIME_ROOT -u LD_LIBRARY_PATH /opt/venvs/forge/bin/python -u smol_full.py cpu >logs/smol-full-cpu 2>&1
env -u TT_METAL_HOME -u TT_METAL_RUNTIME_ROOT -u LD_LIBRARY_PATH flock -w 900 /tmp/ttrl-locks/chip21.lock /opt/venvs/forge/bin/python -u smol_full.py native >logs/smol-full-native 2>&1
