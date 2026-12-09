#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="/tmp/tt-readiness-rl:/tmp/tt-readiness-hopper/sim:/tmp/tt-readiness-hopper/lib"
export PATH="/tmp/tt-readiness-hopper/usr/bin:$PATH"
export TT_METAL_HOME=/tmp/tt-readiness-hopper/lib/ttnn TT_METAL_RUNTIME_ROOT=/tmp/tt-readiness-hopper/lib/ttnn TT_METAL_CACHE=/data/s2/minseok/tt-readiness-nov24/cache
export TT_METAL_SFPI_PATH=/data/s2/minseok/tt-readiness-nov24/sfpi TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec timeout -k 60 1500 /workspace/workspace/.venv/bin/python -u record_hopper.py
