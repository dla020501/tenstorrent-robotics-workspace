#!/bin/bash
set -e
replay_root=/data/s2/minseok/vla-web-replays/libero
study_root=/data/s2/minseok/vla7
source "$study_root/base_env.sh"
export TT_VISIBLE_DEVICES="$1" TT_METAL_VISIBLE_DEVICES="$1" REPLAY_SERIES="$2"
shift 2
case "$1" in
  pi0_native_roll.py) export PYTHONPATH="$study_root/src/tt-metal:$PYTHONPATH";;
  oft_torch.py|adapter_torch.py|merge_tall.py) export PYTHONPATH="$study_root/mergepy:$PYTHONPATH";;
  pi0_torch.py) source /workspace/workspace/outputs/tt_research_readiness/bundle.sh; export PYTHONPATH="$study_root/smolvision:/workspace/workspace:$PYTHONPATH";;
esac
cd "$replay_root"
export HF_HUB_OFFLINE=1 WANDB_MODE=offline
exec /workspace/workspace/.venv/bin/python -u "$@"
