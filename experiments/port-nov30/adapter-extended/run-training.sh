#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/work"
while [[ ! -f "$here/features.ok" ]]; do sleep 2; done
/opt/venvs/forge/bin/python "$here/train.py" cpu >"$here/logs/train-cpu.log" 2>&1
export PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8
export TT_METAL_CACHE="$here/work/cache" TMPDIR="$here/work/tmp"
mkdir -p "$TT_METAL_CACHE" "$TMPDIR"
flock -w 1200 /tmp/ttrl-locks/chip13.lock /opt/venvs/forge/bin/python -u "$here/train.py" tt >"$here/logs/train-tt.log" 2>&1
