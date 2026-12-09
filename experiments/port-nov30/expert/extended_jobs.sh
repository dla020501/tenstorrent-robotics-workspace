#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
while [[ ! -s results/octo-extended-inputs.json ]]; do sleep 3; done
taskset -c 36-39 /workspace/workspace/.venv/bin/python extended_train.py cpu >logs/extended-cpu.log 2>&1
exec 9>/tmp/ttrl-locks/chip21.lock
flock -w 1400 9
export TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
mkdir -p extended/cache extended/tmp
export TT_METAL_CACHE="$D/extended/cache" TMPDIR="$D/extended/tmp"
(cd extended && timeout 600 taskset -c 48-53 /opt/venvs/forge/bin/python -u "$D/extended_train.py" tt) >logs/extended-tt.log 2>&1
FP32_RUN="$D/octo" timeout 900 taskset -c 48-53 ./run.sh 21 octo-extended residual_gain.py octo extended 0 1 2 >logs/octo-extended-roll.log 2>&1
