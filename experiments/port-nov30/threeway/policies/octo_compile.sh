#!/bin/bash
set -eu
D=/data/s2/minseok/port-nov30/threeway/policies
cd "$D/work"
export PYTHONPATH="$D/work/jaxdeps:/data/s2/minseok/vla7/src/octo" JAX_PLATFORMS=tt OMP_NUM_THREADS=4 EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 HF_HUB_OFFLINE=1 TMPDIR="$D/work/compile-sampler-$$" TT_METAL_CACHE="$D/work/compile-tt"
mkdir -p "$TMPDIR" "$TT_METAL_CACHE"
flock -w 180 /tmp/ttrl-locks/chip13.lock timeout -k 4 100 /opt/venvs/blacksmith/bin/python -u "$D/octo_compile_sampler.py" > "$D/logs/octo-native-stochastic-compile" 2>&1
