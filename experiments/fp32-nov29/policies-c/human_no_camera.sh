#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
s=/data/s2/minseok/vla7/src/HumanVLA
sed -e 's/enable_camera : True/enable_camera : False/' -e 's/enable_camera_tensor : True/enable_camera_tensor : False/' "$s/cfg/student_rearrangement.yaml" > "$root/native/no-sensor-diagnostic.yaml"
source /data/s2/minseok/fp32-nov29/mid/native_runtime.sh
export PYTHONPATH="$s:$PYTHONPATH"
cd "$s"
exec timeout 60 python -u main.py --test --eval --headless --debug --sim_device cpu --pipeline cpu --name human-fp32-n29-no-camera --logging_prefix "$root/native" --data_prefix "$s" --cfg "$root/native/no-sensor-diagnostic.yaml" --ckpt /data/s2/minseok/vla7/downloads/HumanVLA/student.pth --num_envs 1
