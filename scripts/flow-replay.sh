#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv=${FLOW_VENV:-"$root/.venv-flow"}
venv=$(cd -- "$venv" && pwd -P)
src="$venv/src/FlowPolicy/third_party"
export PYTHONPATH="$src/mujoco-py-2.1.2.14:$src/rrl-dependencies/mjrl:$src/rrl-dependencies/mj_envs"
export MUJOCO_PY_MUJOCO_PATH="$venv/src/mujoco210" MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The legacy Cython-generated bindings target the C type checks of GCC 13.
if [[ -z ${CC:-} ]] && command -v gcc-13 >/dev/null; then export CC=gcc-13; fi
exec "$venv/bin/python" "$root/scripts/flow_replay.py" "$@"
