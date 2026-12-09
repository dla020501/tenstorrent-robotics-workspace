#!/bin/bash
set -eu
motion_src=$(cd "$(dirname "$0")" && pwd)
source /data/s2/minseok/fp32-nov29/mid/native_runtime.sh
exec python -u "$motion_src/human_motion_sim.py" "$@"
