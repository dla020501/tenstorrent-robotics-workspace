#!/usr/bin/env bash
set -eu
repo=${DECPLM_REPO:-/workspace/workspace/Decentralized-Pinch-Lift-Move}
experiment=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$experiment/tmp" "$experiment/tcache"
cd "$experiment"
export TMPDIR="$experiment/tmp" TT_METAL_CACHE="$experiment/tcache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TT_VISIBLE_DEVICES=9 TT_METAL_VISIBLE_DEVICES=9 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
export PYTHONPATH="$repo:$repo/.venv-tt/lib/python3.12/site-packages"
backend=$1
interpreter="$repo/.venv-tt/bin/python"
if [[ $backend == tt-xla ]]; then interpreter=/opt/venvs/forge/bin/python; fi
exec "$interpreter" -u -m decplm_mujoco.experiments.verify_native_ppo --backend "$backend" --device-id 9 --output "$2"
