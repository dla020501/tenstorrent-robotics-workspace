#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
export EXPECTED_TT_NODE=29 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
export TT_METAL_CACHE="$PWD/work/forge" TMPDIR="$PWD/work/tmp"
mkdir -p "$TMPDIR"
for name in humanvla dexvla dreamvla groot divla edgevla smolvla; do
 for arm in cpu native port; do
  if [[ -s "results/$name-$arm.json" ]]; then continue; fi
  if ! env -u PYTHONPATH -u LD_LIBRARY_PATH -u TT_METAL_HOME -u TT_METAL_RUNTIME_ROOT flock -w 600 /tmp/ttrl-locks/chip21.lock /opt/venvs/forge/bin/python -u compare.py "$name" "$arm" >"logs/$name-$arm" 2>&1; then echo "$name $arm see logs"; fi
 done
done
