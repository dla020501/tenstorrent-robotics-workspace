#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
./run.sh evaluate.py original cpu > logs/eval-original-cpu.log 2>&1 &
osmall=$!
./run.sh author_updated.py original cpu > logs/author-original-cpu.log 2>&1 &
olarge=$!
while [[ ! -s author_runs/author-xla-trained-xla-seed0-parity.json ]]; do sleep 3; done
# The previous command publishes its JSON before its device finishes closing.
flock -w 60 /tmp/ttrl-locks/chip17.lock true
./run.sh author_updated.py original xla > logs/author-original-xla.log 2>&1
./run.sh evaluate.py original xla > logs/eval-original-xla.log 2>&1
wait "$osmall" "$olarge"
