#!/bin/bash
set -u
cd "$(dirname "$0")"
for spec in '0 dw' '1 dw' '1 dx' '0 dx' '1 forward' '0 forward' '3 dw' '5 dw' '5 dx' '1 patch_dw' '0 patch_dw'; do
 read -r idx arm <<< "$spec"
 timeout -k 10 155 ./run.sh probe.py "$idx" "$arm" > "logs/$(printf '%02d' "$idx")_${arm}.log" 2>&1
done
