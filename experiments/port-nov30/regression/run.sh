#!/bin/bash
set -e
d=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
export HF_HUB_OFFLINE=1 WANDB_MODE=offline EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13
export PYTHONPATH="$d:$d/vendor:/data/s2/minseok/vla7/dexpy:$PYTHONPATH"
for model in "${@:-}"; do
    case "$model" in
      human) launch=(human_motion.py);;
      dexvla|divla) launch=(dex.py "$model");;
      edge) launch=(edge_train.py);;
    esac
    export FP32_RUN="$d/runtime-$model"
    mkdir -p "$FP32_RUN"
    cd "$FP32_RUN"
    if [[ "$model" != divla && "$model" != dexvla ]]; then
      modelpath="$d:$d/vendor:/data/s2/minseok/vla7/py"
    else
      modelpath="$d:$d/vendor:/data/s2/minseok/vla7/dexpy"
    fi
    if ! PYTHONPATH="$modelpath:$PYTHONPATH" flock -w 900 /tmp/ttrl-locks/chip13.lock /workspace/workspace/.venv/bin/python -u "$d/${launch[0]}" "${launch[@]:1}" >"$d/logs/$model.log" 2>&1; then
      echo "$model exited; see log"
    else
      echo "$model completed"
    fi
done
