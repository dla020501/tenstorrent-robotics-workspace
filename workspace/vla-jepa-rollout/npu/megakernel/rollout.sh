#!/bin/bash
set -eu
root=/workspace/vla-jepa-rollout/npu/megakernel
LIBERO_CONFIG_PATH=/data/s2/minseok/vla-jepa/rollout-sim-config PYTHONPATH=/workspace/workspace/third_party/LIBERO \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
exec /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u /workspace/vla-jepa-base-p150/demo/harness/libero_client.py \
  --socket "$root/policy.sock" --out "$root/results" --suites libero_spatial,libero_object,libero_goal,libero_10 \
  --tasks 0 --episodes 0 --workers 1 --video-mode all --full-render --video-every-step --dump-obs 100
