#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work="$PWD"
mkdir -p "$work/act-full/tmp" "$work/act-full/cache"
export TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$work/act-full/tmp" TT_METAL_CACHE="$work/act-full/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
ulimit -c 0
exec 9>/tmp/ttrl-locks/chip21.lock
flock -w 600 9
exec 8>/tmp/tt-latency-fullcpu.lock
flock -w 600 8
cd "$work/act-full"
taskset -c 48-51 /usr/bin/python3 "$work/pcie_proof.py" before_process rollout
timeout 1400 taskset -c 48-51 /opt/venvs/forge/bin/python -u "$work/act_full_resume.py" > evaluation.log 2>&1
taskset -c 48-51 /usr/bin/python3 "$work/pcie_proof.py" after_process rollout
