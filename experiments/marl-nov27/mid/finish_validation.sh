#!/bin/bash
set -eu
cd "$(dirname "$0")"
while ! test -s eval-online-xla.json; do sleep 3; done
./run.sh resident_ppo.py xla native-batch-cpu.pt repeat-xla > logs/repeat-xla.log 2>&1
./run.sh fixed_inputs.py xla > logs/fixed-inputs.log 2>&1
./compare_original.sh
