#!/bin/bash
set -u
root=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/fp32-nov29/mid/native_runtime.sh
s=/data/s2/minseok/vla7/src/HumanVLA
export PYTHONPATH="$s:$PYTHONPATH"
cd "$s"
exec timeout 90 python -u main.py --test --eval --headless --debug --sim_device cpu --pipeline cpu --name human-fp32-n29 --logging_prefix "$root/native" --data_prefix "$s" --cfg cfg/student_rearrangement.yaml --ckpt /data/s2/minseok/vla7/downloads/HumanVLA/student.pth --num_envs 1
