#!/bin/bash
set -eu
cd "$(dirname "$0")"
here=$PWD
repo=/workspace/workspace/Decentralized-Pinch-Lift-Move
export TT_VISIBLE_DEVICES=19 TT_METAL_VISIBLE_DEVICES=19 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
export PYTHONPATH="$repo:$repo/.venv-tt/lib/python3.12/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1
unset LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
export TMPDIR="$here/tmp" TT_METAL_CACHE="$here/cache"
mkdir -p "$TMPDIR" "$TT_METAL_CACHE" logs rollouts
ulimit -c 0
py=/opt/venvs/forge/bin/python
for be in cpu tt-xla; do
 "$py" -u -m decplm_mujoco.experiments.verify_native_ppo --backend "$be" --device-id 19 --output "$here/matched-$be" >"logs/matched-$be" 2>&1
 "$py" -u -m decplm_mujoco.cli train --backend "$be" --device-id 19 --physics-engine physx --num-envs 2 --iterations 4 --rollout-steps 24 --epochs 2 --minibatches 2 --seed 20261125 --checkpoint-every 2 --output-dir "$here/online-$be" >"logs/online-$be" 2>&1
done
for train in cpu tt-xla; do
 for ev in cpu tt-xla; do
 "$py" -u rollout.py --training-arm "$train" --backend "$ev" --device-id 19 --seeds 42100 42101 42102 --output rollouts --checkpoint "online-$train/checkpoint.pt" >"logs/$train--$ev" 2>&1
 done
done
"$py" -u rollout.py --training-arm author --backend cpu --device-id 19 --seeds 42100 42101 42102 --output rollouts >logs/author 2>&1
"$py" -u replay_fp32.py "$here" --device-id 19 >logs/replay 2>&1
