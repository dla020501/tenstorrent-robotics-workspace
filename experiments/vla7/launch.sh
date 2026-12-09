#!/bin/bash
set -eu
cd /data/s2/minseok/vla7
source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
export PYTHONPATH="/data/s2/minseok/vla7/py:/workspace/workspace:$PYTHONPATH"
export TT_VISIBLE_DEVICES="$2" TT_METAL_VISIBLE_DEVICES="$2" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
/workspace/workspace/.venv/bin/python -u run_policy.py "$1" > "logs/$1.run" 2>&1
