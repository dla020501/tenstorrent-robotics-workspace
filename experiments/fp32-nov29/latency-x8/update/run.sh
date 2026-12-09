#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work="$PWD"
mkdir -p tmp cache
ulimit -c 0
export TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$work/tmp" TT_METAL_CACHE="$work/cache" PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
exec 9>/tmp/ttrl-locks/chip21.lock
flock -w 180 9
exec 8>/tmp/tt-latency-fullcpu.lock
flock -w 180 8
taskset -c 48-51 /usr/bin/python3 pcie_proof.py before_process act
timeout 245 taskset -c 48-51 /opt/venvs/forge/bin/python -u bench.py >run.log 2>&1
taskset -c 48-51 /usr/bin/python3 pcie_proof.py after_process act
