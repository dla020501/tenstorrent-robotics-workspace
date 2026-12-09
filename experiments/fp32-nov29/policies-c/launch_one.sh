#!/bin/bash
set -eu
name=$1;chip=$2;shift 2
here=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/vla7/base_env.sh
case "$name" in
  dexvla|divla|dex-transfer|di-transfer) extra=/data/s2/minseok/vla7/dexpy;;
  edge*) extra=/data/s2/minseok/vla7/py;;
  *) extra=/data/s2/minseok/vla7/py;;
esac
export FP32_RUN="$here/$name-run" TT_VISIBLE_DEVICES="$chip" TT_METAL_VISIBLE_DEVICES="$chip" PYTHONPATH="$here:$extra:$PYTHONPATH" HF_HUB_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$FP32_RUN"
cd "$FP32_RUN"
wrapper=()
if [[ "$chip" != cpu ]]; then wrapper=(flock -w 1200 "/tmp/ttrl-locks/chip$chip.lock"); fi
"${wrapper[@]}" timeout 3600 /workspace/workspace/.venv/bin/python -u "$here/$1" "${@:2}" > "$here/logs/$name.log" 2>&1
