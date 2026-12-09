#!/bin/bash
set -eu
root=/workspace/vla-jepa-training
LIBERO_CONFIG_PATH=/data/s2/minseok/vla-jepa/rollout-sim-config PYTHONPATH=/workspace/workspace/third_party/LIBERO \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
exec /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u /workspace/vla-jepa-base-p150/demo/harness/libero_client.py --socket "$2" --out "$1" --units 'goal:0:0-3;goal:0:4-6;goal:0:7-9' --workers 3 --video-mode all
