#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PJRT_DEVICE=TT TT_VISIBLE_DEVICES=28 TT_METAL_VISIBLE_DEVICES=28 XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp28" TT_METAL_CACHE="$PWD/cache28"
mkdir -p "$TMPDIR" "$TT_METAL_CACHE"
exec flock -n /tmp/ttrl-locks/chip28.lock timeout 360 /opt/venvs/forge/bin/python -u counterbalanced.py
