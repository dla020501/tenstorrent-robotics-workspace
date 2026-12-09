#!/bin/bash
set -eu
source /data/s2/minseok/vla7/human_isaac_env.sh
export LD_LIBRARY_PATH=/data/s2/minseok/marl-nov25/mapush/native/lib/stubs:$LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /data/s2/minseok/vla7/src/HumanVLA
exec /data/s2/minseok/vla7/isaac/venv/bin/python -u main.py --sim_device cpu --pipeline cpu --headless --num_envs 1 --test --cfg cfg/student_rearrangement.yaml --ckpt /data/s2/minseok/vla7/downloads/HumanVLA/student.pth --name human_cpu_recheck_with_weights --logging_prefix /data/s2/minseok/marl-nov25/human
