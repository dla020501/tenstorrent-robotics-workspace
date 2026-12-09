#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
D="$PWD"
export EXPECTED_TT_NODE=${DREAM_TT_NODE:-21} EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=${DREAM_TT_SELECTOR:-29} TT_METAL_VISIBLE_DEVICES=${DREAM_TT_SELECTOR:-29} PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$D/work/forge" TMPDIR="$D/work/dream-tmp-${1}-${EXPECTED_TT_NODE:-cpu}-$$" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
mkdir -p "$TMPDIR"
arm=$1
if [[ $arm = cpu* ]]; then
  env -u LD_LIBRARY_PATH /opt/venvs/forge/bin/python -u dream_full.py "$arm" > "logs/dream-full-$arm" 2>&1
else
  env -u LD_LIBRARY_PATH flock -w 450 "/tmp/ttrl-locks/chip$EXPECTED_TT_NODE.lock" timeout -k 4 270 /opt/venvs/forge/bin/python -u dream_full.py "$arm" > "logs/dream-full-$arm" 2>&1
fi
