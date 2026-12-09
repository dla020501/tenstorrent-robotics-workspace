#!/bin/bash
set -u
cd "$(dirname "$0")"
for num in 1 8 15 16 17 32 33; do timeout -k 10 100 ./run.sh boundary.py "$num" > "logs/boundary$num.log" 2>&1; done
