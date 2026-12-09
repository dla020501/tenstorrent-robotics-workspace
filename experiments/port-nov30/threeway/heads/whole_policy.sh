#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export FP32_RUN="$here/wpolicy-$1-$2" TT_VISIBLE_DEVICES="${4:-5}" TT_METAL_VISIBLE_DEVICES="${4:-5}" EXPECT_NODE="${5:-5}" XLA_STABLEHLO_COMPILE=1 PJRT_DEVICE=TT HF_HUB_OFFLINE=1
mkdir -p "$FP32_RUN"
if [[ "$2" = native-tt ]];then
 export PYTHONPATH="/data/s2/minseok/vla7/mergepy:$here/native-extra:/workspace/workspace:/workspace/workspace/.venv/lib/python3.12/site-packages"
 py=/opt/venvs/forge/bin/python
else
 source /data/s2/minseok/vla7/base_env.sh
 export PYTHONPATH="/data/s2/minseok/vla7/mergepy:$PYTHONPATH"
 py=/workspace/workspace/.venv/bin/python
fi
cd "$FP32_RUN"
ulimit -c 0
exec timeout -k 15 900 taskset -c "$3" "$py" -u "$here/whole_policy.py" "$1" "$2"
