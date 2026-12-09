#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
name=$1
arm=$2
export FP32_RUN="$here/work-$name-$arm" TT_VISIBLE_DEVICES=5 TT_METAL_VISIBLE_DEVICES=5 XLA_STABLEHLO_COMPILE=1 PJRT_DEVICE=TT
mkdir -p "$FP32_RUN"
if [[ "$arm" = native-tt ]]; then
 export PYTHONPATH="$here/native-extra:/workspace/workspace:/workspace/workspace/.venv/lib/python3.12/site-packages"
 export TT_METAL_CACHE="$FP32_RUN/cache" TMPDIR="$FP32_RUN/tmp"
 mkdir -p "$TT_METAL_CACHE" "$TMPDIR"
 py=/opt/venvs/forge/bin/python
else
 source /data/s2/minseok/vla7/base_env.sh
 py=/workspace/workspace/.venv/bin/python
fi
cd "$FP32_RUN"
if [[ "$arm" = author-cpu ]]; then exec "$py" -u "$here/fullhead.py" "$name" "$arm"; else exec flock -w 1800 /tmp/ttrl-locks/chip5.lock "$py" -u "$here/fullhead.py" "$name" "$arm"; fi
