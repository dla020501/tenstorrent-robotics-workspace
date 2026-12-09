#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root="$PWD"
mkdir -p cases/native cache-native
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
ulimit -c 0
export TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17 TT_METAL_CACHE="$root/cache-native" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd cases/native
flock -w 90 /tmp/ttrl-locks/chip17.lock timeout 130 /workspace/workspace/.venv/bin/python -u "$root/native.py" >run.log 2>&1
