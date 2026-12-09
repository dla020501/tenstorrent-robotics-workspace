#!/bin/bash
set -e
here=/data/s2/minseok/port-nov30/demo
policy=$1
aff=$2
export ROLLOUT_PLAN="$3"
source /data/s2/minseok/vla7/base_env.sh
if [ "$policy" = pi0_torch ]; then
 source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
 export PYTHONPATH="/data/s2/minseok/vla7/smolvision:/workspace/workspace:$PYTHONPATH"
else
 export PYTHONPATH="/data/s2/minseok/vla7/mergepy:$PYTHONPATH"
fi
export TT_VISIBLE_DEVICES=5 TT_METAL_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 WANDB_MODE=offline FP32_RUN="$here/$policy-run"
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
exec taskset -c "$aff" /workspace/workspace/.venv/bin/python -u "$here/$policy.py"
