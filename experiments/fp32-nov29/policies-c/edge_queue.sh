#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [[ ! -s weights/edge-cpu.pt ]]; do sleep 2; done
./launch_one.sh edge-cpu-cpu cpu edge_roll.py cpu cpu &
a=$!
./launch_one.sh edge-cpu-tt 24 edge_roll.py cpu tt &
b=$!
while [[ ! -s records/edge.json ]]; do sleep 2; done
./launch_one.sh edge-tt-cpu cpu edge_roll.py tt cpu &
c=$!
./launch_one.sh edge-tt-tt 28 edge_roll.py tt tt &
d=$!
for p in "$a" "$b" "$c" "$d"; do wait "$p"; done
