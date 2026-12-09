#!/bin/bash
set -eu
cd "$(dirname "$0")"
for n in 4 8 16 32; do
 [[ -s "cpu-scaling-$n.json" && -s "cpu-scaling-$n.csv" ]] && continue
 OMP_NUM_THREADS="$n" MKL_NUM_THREADS="$n" OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false \
 flock /tmp/tt-latency-fullcpu.lock taskset -c "0-$((n-1))" /opt/venvs/metal/bin/python -u cpu_scaling.py --threads "$n"
done
