#!/usr/bin/env bash
set -eu
repo=${DECPLM_REPO:-/workspace/workspace/Decentralized-Pinch-Lift-Move}
experiment=$(cd "$(dirname "$0")" && pwd)
cd "$experiment"
mkdir -p tmp tcache
export TMPDIR="$experiment/tmp" TT_METAL_CACHE="$experiment/tcache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo:$repo/.venv-tt/lib/python3.12/site-packages"
export TT_VISIBLE_DEVICES=9 TT_METAL_VISIBLE_DEVICES=9 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
exec /opt/venvs/forge/bin/python replay.py "$experiment" --device-id 9
