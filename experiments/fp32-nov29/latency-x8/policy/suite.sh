#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p link
cat /proc/sys/kernel/random/boot_id >link/run-boot.txt
python -c "from link_proof import link_snapshot; link_snapshot('suite','preflight',False)"
./run.sh cpu vector dot_primitive native native_no_const_eval
./run.sh tt vector dot_primitive native native_no_const_eval
python -c "from link_proof import link_snapshot; link_snapshot('suite','finish',False)"
/opt/venvs/forge/bin/python pack.py
