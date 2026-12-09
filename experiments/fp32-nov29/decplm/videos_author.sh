#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
repo=/workspace/workspace/Decentralized-Pinch-Lift-Move
export TMPDIR="$here/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH="$repo"
pids=()
for seed in 42100 42101 42102; do
 "$repo/.venv-tt/bin/python" -m decplm_mujoco.experiments.render_physx_recording --directory "rollouts/author--cpu/$seed" > "logs/author-render-$seed" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
/opt/venvs/forge/bin/python score_fp32.py "$here"
