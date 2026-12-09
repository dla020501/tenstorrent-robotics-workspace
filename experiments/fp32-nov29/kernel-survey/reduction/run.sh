#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TT_VISIBLE_DEVICES=15 TT_METAL_VISIBLE_DEVICES=15 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
unset TT_METAL_HOME TT_METAL_RUNTIME_ROOT LD_LIBRARY_PATH PYTHONPATH
flock -n /tmp/ttrl-locks/chip15.lock bash -c '
for w in native wheel082; do
  mkdir -p "$w-cache" "$w-work"
  envdir=/opt/venvs/metal/lib/python3.12/site-packages
  if [ "$w" = wheel082 ]; then envdir="$PWD/wheel082"; fi
  env PYTHONPATH="$envdir" TT_METAL_HOME="$envdir/ttnn" TT_METAL_RUNTIME_ROOT="$envdir/ttnn" TT_METAL_CACHE="$PWD/$w-cache" timeout 420 /opt/venvs/metal/bin/python -u reduction_probe.py > "$w.log" 2>&1
  echo "$w exit $?"
done'
