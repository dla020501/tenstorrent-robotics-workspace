#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 XLA_STABLEHLO_COMPILE=1
export TMPDIR="$here/work/tmp" HF_MODULES_CACHE="$here/work/hf-$1" TT_METAL_CACHE="$here/work/metal" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p "$TMPDIR" "$TT_METAL_CACHE" "$HF_MODULES_CACHE" "$here/logs"
if [[ "$1" == stock ]]; then
  export TT_VISIBLE_DEVICES=13 TT_METAL_VISIBLE_DEVICES=13 EXPECTED_TT_NODE=13 EXPECTED_TT_WIDTH=8 PJRT_DEVICE=TT
  exec flock -w 180 /tmp/ttrl-locks/chip13.lock /opt/venvs/forge/bin/python -u "$here/probe.py" stock
fi
exec /opt/venvs/forge/bin/python -u "$here/probe.py" cpu
