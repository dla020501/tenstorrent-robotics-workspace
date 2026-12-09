#!/bin/bash
set -eu
study="${VLA_SOURCE_ROOT:-/data/s2/minseok/vla7}"
script_root="$(cd "$(dirname "$0")" && pwd)"
source "$study/base_env.sh"
cd "$script_root"
export TT_VISIBLE_DEVICES="$1" TT_METAL_VISIBLE_DEVICES="$1" REPLAY_SERIES="$2"
export HF_HUB_OFFLINE=1 WANDB_MODE=offline
shift 2
if [[ "$1" = smol_gain.py || "$1" = smol_matched.py || "$1" = smol_expert_layer.py || "$1" = smol_expert_block.py || "$1" = smol_full_expert.py || "$1" = smol_full_roll.py || "$1" = smol_full_fixed.py || "$1" = smol_full_roll_npu.py || "$1" = smol_full_fast_check.py ]]; then
  source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
  export PYTHONPATH="$study/smolvision:/workspace/workspace:$PYTHONPATH"
fi
exec "${VLA_POLICY_PYTHON:-/workspace/workspace/.venv/bin/python}" -u "$@"
