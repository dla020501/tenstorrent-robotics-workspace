#!/bin/bash
set -eu
training_root=$(cd "$(dirname "$0")" && pwd)
cd "$training_root"
stack=$1
if [[ "$stack" == bundle ]]; then
 source /workspace/workspace/outputs/tt_research_readiness/bundle.sh
 probe_python=/workspace/workspace/.venv/bin/python
else
 probe_python=/opt/venvs/metal/bin/python
fi
export TT_VISIBLE_DEVICES=29 TT_METAL_VISIBLE_DEVICES=29 TT_METAL_CACHE="$training_root/cache-$stack" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TT_METAL_CACHE"
exec flock -w 80 /tmp/ttrl-locks/chip29.lock timeout 150 "$probe_python" -u probe.py "$stack"
