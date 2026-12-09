#!/bin/bash
set -eu
D=/data/s2/minseok/port-nov30/threeway/policies
cd "$D/work"
export EXPECTED_TT_NODE=29 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PYTHONPATH="$D/work/jaxdeps:/data/s2/minseok/vla7/src/octo" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
JAX_PLATFORMS=cpu /opt/venvs/blacksmith/bin/python -u "$D/octo_full.py" cpu >"$D/logs/octo-full-cpu" 2>&1
JAX_PLATFORMS=tt flock -w 900 /tmp/ttrl-locks/chip21.lock /opt/venvs/blacksmith/bin/python -u "$D/octo_full.py" native >"$D/logs/octo-full-native" 2>&1
