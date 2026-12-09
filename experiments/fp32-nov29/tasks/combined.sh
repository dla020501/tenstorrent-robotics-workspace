#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export TT_VISIBLE_DEVICES=20 TT_METAL_VISIBLE_DEVICES=20 FP32_RUN="$here/strict/roll-worker"
export PYTHONPATH="$here:/data/s2/minseok/vla7/aloha_deps:$PYTHONPATH" HF_HUB_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$FP32_RUN"/{tmp,cache}
cd "$here/strict"
exec 9>/tmp/ttrl-locks/chip20.lock
flock -n 9
while [[ ! -f rl-RLinf-VLA.pt ]]; do sleep 2; done
env -u LD_LIBRARY_PATH -u PYTHONPATH -u TT_METAL_HOME -u TT_METAL_RUNTIME_ROOT PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TMPDIR="$FP32_RUN/tmp" TT_METAL_CACHE="$FP32_RUN/cache" /opt/venvs/forge/bin/python -u "$here/open_update.py" >open_update.log 2>&1
/workspace/workspace/.venv/bin/python -u "$here/rl_eval.py" both >eval.log 2>&1
