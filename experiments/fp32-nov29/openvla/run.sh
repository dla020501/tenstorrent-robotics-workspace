#!/bin/bash
set -eo pipefail
source /data/s2/minseok/vla7/base_env.sh
cd /data/s2/minseok/fp32-nov29/openvla
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TT_VISIBLE_DEVICES=9 TT_METAL_VISIBLE_DEVICES=9
export PYTHONPATH="/data/s2/minseok/vla7/src/tt-metal:$PYTHONPATH"
exec /workspace/workspace/.venv/bin/python -u "$@"
