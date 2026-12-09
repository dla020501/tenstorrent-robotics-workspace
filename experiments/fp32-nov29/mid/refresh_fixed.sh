#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [[ ! -f strict-ready.json ]]; do sleep 2; done
./run.sh fixed_inputs.py xla > logs/strict-fixed.log 2>&1
cp fixed-inputs.json strict-fixed-inputs.json
