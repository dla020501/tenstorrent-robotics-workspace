#!/usr/bin/env bash
set -eu
repo=${DECPLM_REPO:-/workspace/workspace/Decentralized-Pinch-Lift-Move}
experiment=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$experiment/tmp" "$experiment/tcache"
cd "$experiment"
export TT_METAL_CACHE="$experiment/tcache" TMPDIR="$experiment/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export TT_VISIBLE_DEVICES=9 TT_METAL_VISIBLE_DEVICES=9 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
export PYTHONPATH="$repo:$repo/.venv-tt/lib/python3.12/site-packages"
eval_backend="$1"
train_backend="$2"
interpreter="$repo/.venv-tt/bin/python"
if [[ $eval_backend == tt-xla ]]; then interpreter=/opt/venvs/forge/bin/python; fi
args=()
if [[ $train_backend != author ]]; then args+=( --checkpoint "$experiment/online-$train_backend/checkpoint.pt" ); fi
exec "$interpreter" -u "$experiment/rollout.py" --training-arm "$train_backend" --backend "$eval_backend" --device-id 9 --seeds 42100 42101 42102 --output "$experiment/rollouts" "${args[@]}"
