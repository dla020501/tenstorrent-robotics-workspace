#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd); cd "$d"
env LIBERO_CONFIG_PATH=/data/s2/minseok/vla-jepa/rollout-sim-config PYTHONPATH=/workspace/workspace/third_party/LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 OMP_NUM_THREADS=1 /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python initial_observation.py >initial_observation.log 2>&1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
env PYTHONPATH="$d/jax-standard:/data/s2/minseok/vla7/src/openpi/src:/data/s2/minseok/vla7/src/openpi/packages/openpi-client/src" taskset -c 46-61 /workspace/workspace/.venv/bin/python export_sampler.py >export_sampler.log 2>&1
( export JAX_PLATFORMS=tt TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 EXPECT_NODE=21; flock -w 450 /tmp/ttrl-locks/chip21.lock timeout -k 5 110 /opt/venvs/forge/bin/python run_sampler.py graph-sampler-tt >graph-sampler-tt.log 2>&1 ) &
chip=$!
taskset -c 46-61 /opt/venvs/forge/bin/python run_sampler.py graph-sampler-cpu >graph-sampler-cpu.log 2>&1
wait "$chip"
