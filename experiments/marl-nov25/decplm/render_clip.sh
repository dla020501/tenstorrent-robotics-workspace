#!/usr/bin/env bash
set -eu
repo=${DECPLM_REPO:-/workspace/workspace/Decentralized-Pinch-Lift-Move}
experiment=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$experiment/tmp" "$experiment/tcache"
export TMPDIR="$experiment/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 MUJOCO_GL=egl PYTHONPATH="$repo"
exec "$repo/.venv-tt/bin/python" -m decplm_mujoco.experiments.render_physx_recording --directory "$1"
