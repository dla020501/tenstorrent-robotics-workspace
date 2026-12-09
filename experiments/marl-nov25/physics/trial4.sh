#!/bin/bash
set -eu
cd /workspace/workspace
export TT_VISIBLE_DEVICES=5 TT_METAL_VISIBLE_DEVICES=5 TT_METAL_TRACE_ALLOC_TRACKING=1 TT_ISAAC_DATA=/workspace/workspace/outputs/tt_isaac/source_nominal
export TT_ISAAC_DEVICE_LOCK_DIR=/data/s2/minseok/marl-nov25/physics OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/data/s2/minseok/marl-nov25/physics/tmp TT_METAL_CACHE=/data/s2/minseok/marl-nov25/physics/cache
ulimit -c 0
timeout -k 60 1200 .venv/bin/python -u -m tt_isaac.mujoco_simulator_worker_v11 /data/s2/minseok/marl-nov25/physics 2026112500050004
