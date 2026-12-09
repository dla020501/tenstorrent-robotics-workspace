#!/bin/bash
set -eu
cd /data/s2/minseok/port-nov30/threeway/policies
export EXPECTED_TT_NODE=29 EXPECTED_TT_WIDTH=8 TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PYTHONPATH="$PWD/work/jaxdeps:/data/s2/minseok/vla7/src/octo" OMP_NUM_THREADS=4
JAX_PLATFORMS=cpu /opt/venvs/blacksmith/bin/python -u octo_jax.py cpu >logs/octo-jax-cpu 2>&1
JAX_PLATFORMS=tt flock -w 900 /tmp/ttrl-locks/chip21.lock /opt/venvs/blacksmith/bin/python -u octo_jax.py native >logs/octo-jax-native 2>&1
