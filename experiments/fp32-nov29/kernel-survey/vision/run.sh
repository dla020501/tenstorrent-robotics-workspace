#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root="$PWD"
mkdir -p tmp cache cases
ulimit -c 0
export TT_VISIBLE_DEVICES=17 TT_METAL_VISIBLE_DEVICES=17 PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$root/tmp" TT_METAL_CACHE="$root/cache"
unset PYTHONPATH LD_LIBRARY_PATH TT_METAL_HOME TT_METAL_RUNTIME_ROOT
exec 9>/tmp/ttrl-locks/chip17.lock
flock -n 9
for subject in positive grid-dream-bilinear affine-grid roi-align interpolate-bilinear interpolate-bilinear-aa interpolate-nearest grid-bicubic grid-3d; do
 mkdir -p "$root/cases/$subject"
 cd "$root/cases/$subject"
 status=0
 timeout 125 /opt/venvs/forge/bin/python -u "$root/probe.py" "$subject" >run.log 2>&1 || status=$?
 printf '%s\n' "$status" >exitcode.txt
done
