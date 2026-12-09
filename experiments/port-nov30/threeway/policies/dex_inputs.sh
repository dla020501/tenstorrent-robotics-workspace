#!/bin/bash
set -eu
D=/data/s2/minseok/port-nov30/threeway/policies
source /data/s2/minseok/vla7/base_env.sh
export PYTHONPATH="/data/s2/minseok/port-nov30/regression:/data/s2/minseok/port-nov30/regression/vendor:/data/s2/minseok/vla7/dexpy:$PYTHONPATH" HF_HUB_OFFLINE=1
cd "$D"
/workspace/workspace/.venv/bin/python -u dex_inputs.py > logs/dex-inp 2>&1
