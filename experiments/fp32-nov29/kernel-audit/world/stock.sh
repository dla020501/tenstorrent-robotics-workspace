#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PJRT_DEVICE=TT TT_VISIBLE_DEVICES=26 TT_METAL_VISIBLE_DEVICES=26 XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp26" TT_METAL_CACHE="$PWD/cache26"
mkdir -p "$TMPDIR" "$TT_METAL_CACHE"
exec flock -n /tmp/ttrl-locks/chip26.lock timeout 360 /opt/venvs/forge/bin/python -u stock.py three
