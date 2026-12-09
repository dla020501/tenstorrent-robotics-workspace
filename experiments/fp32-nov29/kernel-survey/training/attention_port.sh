#!/bin/bash
set -eu
study=$(cd "$(dirname "$0")" && pwd)
cd "$study"
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 TT_METAL_CACHE="$study/cache-bundle" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec flock -w 140 /tmp/ttrl-locks/chip29.lock timeout 120 /workspace/workspace/.venv/bin/python -u attention_port.py
