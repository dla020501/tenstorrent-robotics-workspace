#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [[ ! -s strict-ready.json ]]; do sleep 2; done
pids=()
for train in strict-cpu strict-xla; do
  ./run.sh author_updated.py "$train" cpu > "logs/author-$train-cpu.log" 2>&1 &
  pids+=("$!")
  ./run.sh evaluate.py "$train" cpu > "logs/eval-$train-cpu.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
