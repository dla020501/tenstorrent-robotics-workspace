#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
repo=/workspace/workspace/Decentralized-Pinch-Lift-Move
export TMPDIR="$here/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH="$repo"
for train in cpu tt-xla; do
 for ev in cpu tt-xla; do
  for seed in 42100 42101 42102; do
   path="rollouts/$train--$ev/$seed"
   until [[ -s "$path/result.json" ]]; do sleep 2; done
   "$repo/.venv-tt/bin/python" -m decplm_mujoco.experiments.render_physx_recording --directory "$path" >"logs/render-$train-$ev-$seed" 2>&1
  done
 done
done
/opt/venvs/forge/bin/python score_fp32.py "$here"
