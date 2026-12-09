#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PJRT_DEVICE=TT TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TT_METAL_CACHE="$PWD/cache"
mkdir -p "$TMPDIR" "$TT_METAL_CACHE"
exec flock -n /tmp/ttrl-locks/chip29.lock timeout 360 /opt/venvs/forge/bin/python -u moment_control.py
