#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cpu_side() {
    ./run.sh resident_ppo.py cpu > logs/train-cpu.log 2>&1
    ./run.sh evaluate.py cpu cpu > logs/eval-cpu-cpu.log 2>&1 &
    local ev=$!
    ./run.sh author_updated.py cpu cpu > logs/author-cpu-cpu.log 2>&1
    wait "$ev"
}
cpu_side &
cside=$!
./run.sh smoke.py xla > logs/smoke.log 2>&1
./run.sh resident_ppo.py xla > logs/train-xla.log 2>&1
./run.sh evaluate.py xla cpu > logs/eval-xla-cpu.log 2>&1 &
csmall=$!
./run.sh author_updated.py xla cpu > logs/author-xla-cpu.log 2>&1 &
clarge=$!
./run.sh fixed_inputs.py xla > logs/fixed.log 2>&1
./run.sh evaluate.py cpu xla > logs/eval-cpu-xla.log 2>&1
./run.sh evaluate.py xla xla > logs/eval-xla-xla.log 2>&1
./run.sh author_updated.py cpu xla > logs/author-cpu-xla.log 2>&1
./run.sh author_updated.py xla xla > logs/author-xla-xla.log 2>&1
wait "$cside" "$csmall" "$clarge"
