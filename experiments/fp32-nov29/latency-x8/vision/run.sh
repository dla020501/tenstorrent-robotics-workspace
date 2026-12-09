#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work="$PWD"
mkdir -p forge native tmp
ulimit -c 0
export TT_VISIBLE_DEVICES=21 TT_METAL_VISIBLE_DEVICES=21 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$work/tmp"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
exec 9>/tmp/ttrl-locks/chip21.lock
flock -w 180 9
exec 8>/tmp/tt-latency-fullcpu.lock
flock -w 180 8
run_checked(){
    local name="$1"; shift
    taskset -c 48-51 /usr/bin/python3 "$work/pcie_proof.py" before_process "$name"
    "$@"
    taskset -c 48-51 /usr/bin/python3 "$work/pcie_proof.py" after_process "$name"
}
cd "$work/forge"
run_checked torch_xla env PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 TT_METAL_CACHE="$work/cache-xla" timeout 165 taskset -c 48-51 /opt/venvs/forge/bin/python -u "$work/measure.py" torch_xla >run.log 2>&1
cd "$work/native"
wheel=/data/s2/minseok/fp32-nov29/kernel-survey/reduction/wheel082
run_checked ttnn082 env PYTHONPATH="$wheel" TT_METAL_HOME="$wheel/ttnn" TT_METAL_RUNTIME_ROOT="$wheel/ttnn" TT_METAL_CACHE="$work/cache-082" timeout 165 taskset -c 48-51 /opt/venvs/metal/bin/python -u "$work/measure.py" ttnn082 >run.log 2>&1
