#!/usr/bin/env bash
set -eu
repo=${DECPLM_REPO:-/workspace/workspace/Decentralized-Pinch-Lift-Move}
experiment=$(cd "$(dirname "$0")" && pwd)
cd "$experiment"
mkdir -p tmp tcache
export TMPDIR="$experiment/tmp" TT_METAL_CACHE="$experiment/tcache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$repo:$repo/.venv-tt/lib/python3.12/site-packages"
forge=/opt/venvs/forge/bin/python
"$forge" -m decplm_mujoco.experiments.verify_native_ppo --backend cpu --device-id 9 --output "$experiment/forge-matched-cpu"
"$forge" -m decplm_mujoco.cli train --backend cpu --device-id 9 --physics-engine physx --num-envs 2 --iterations 4 --rollout-steps 24 --epochs 2 --minibatches 2 --seed 20261125 --checkpoint-every 2 --output-dir "$experiment/forge-cpu"
for arm in author cpu tt-xla; do
  weights=()
  if [[ $arm == cpu ]]; then weights+=(--checkpoint "$experiment/forge-cpu/checkpoint.pt"); fi
  if [[ $arm == tt-xla ]]; then weights+=(--checkpoint "$experiment/online-tt-xla/checkpoint.pt"); fi
  "$forge" rollout.py --training-arm "$arm" --backend cpu --device-id 9 --seeds 42100 42101 42102 --output "$experiment/forge-rollouts" "${weights[@]}"
done
