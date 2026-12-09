#!/usr/bin/env bash
set -eu
repo=${DECPLM_REPO:-/workspace/workspace/Decentralized-Pinch-Lift-Move}
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
cd "$here"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$root/tmp" TT_METAL_CACHE="$root/tcache" TT_VISIBLE_DEVICES=9 TT_METAL_VISIBLE_DEVICES=9 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
export PYTHONPATH="$repo:$repo/.venv-tt/lib/python3.12/site-packages"
training=$1;inference=$2
checkpoint="$root/online-$training/checkpoint.pt"
# The main 3 paired seeds serve only as batching controls. Independent holdout uses 61000–61031.
exec /opt/venvs/forge/bin/python -u batch.py --workers 8 --training "$training" --backend "$inference" --device-id 9 --checkpoint "$checkpoint" --output "$here/rollouts" --seeds 42100 42101 42102 $(seq 61000 61031)
