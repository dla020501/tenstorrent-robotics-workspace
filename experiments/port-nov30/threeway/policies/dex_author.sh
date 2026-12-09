#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
D="$PWD"
export EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$D/work/forge" TMPDIR="$D/work/tmp" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
arm=$1
for m in ${MODELS:-divla dexvla}; do
  if [[ $arm = cpu* ]]; then env -u LD_LIBRARY_PATH /opt/venvs/forge/bin/python -u dex_author.py "$m" "$arm" > "logs/dex-author-$m-$arm" 2>&1
  else env -u LD_LIBRARY_PATH flock -w 400 "/tmp/ttrl-locks/chip$EXPECTED_TT_NODE.lock" timeout -k 3 180 /opt/venvs/forge/bin/python -u dex_author.py "$m" "$arm" > "logs/dex-author-$m-$arm" 2>&1; fi
done
