#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 8>/tmp/tt-latency-fullcpu.lock
flock -w 900 8
for size in 8 16 32; do
 case "$size" in
  8) mask=0-7 ;;
  16) mask=0-7,12-15,20-23 ;;
  32) mask=0-31 ;;
 esac
 taskset -c "$mask" /opt/venvs/metal/bin/python -u cpu_scale.py "$size" --fixtures /data/s2/minseok/fp32-nov29/openvla >"cpu$size.log" 2>&1
done
