#!/bin/bash
set -u
motion_root=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/fp32-nov29/mid/native_runtime.sh
for idx in -1 0; do
  timeout 40 python -u "$motion_root/human_camera_probe.py" "$idx" > "$motion_root/logs/human-raw-camera-$idx.log" 2>&1
  printf '%s %s\n' "$idx" "$?" >> "$motion_root/logs/human-raw-camera-exits.log"
done
