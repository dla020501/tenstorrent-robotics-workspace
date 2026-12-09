#!/bin/bash
set -eu
cd "$(dirname "$0")"
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export PYTHONPATH="/tmp/tt-readiness-rl:/tmp/tt-readiness-hopper/lib:/tmp/tt-readiness-hopper/sim:$PYTHONPATH"
export PATH="/tmp/tt-readiness-hopper/usr/bin:$PATH"
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 OMP_NUM_THREADS=2
export TT_METAL_SFPI_PATH="$TT_METAL_HOME/runtime/sfpi"
exec /workspace/workspace/.venv/bin/python -u hopper_record.py
