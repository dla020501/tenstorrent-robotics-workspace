#!/bin/bash
set -eo pipefail
replay_dir=/data/s2/minseok/vla-web-replays/openrl
source /data/s2/minseok/vla7/base_env.sh
export VLA_RECORD_ID="$1"
replay_chip="$2"
shift 2
if [[ "$replay_chip" != '-' ]]; then
    export TT_VISIBLE_DEVICES="$replay_chip" TT_METAL_VISIBLE_DEVICES="$replay_chip"
fi
if [[ "$1" == official_openvla_hfmatched.py ]]; then
    export HF_MODEL=meta-llama/Llama-2-7b-hf
    export PYTHONPATH="/data/s2/minseok/vla7/src/tt-metal:$PYTHONPATH"
fi
cd "$replay_dir/src"
exec /workspace/workspace/.venv/bin/python -u "$@"
