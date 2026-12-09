#!/bin/bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
cd "$dir"
for name in rollout rollout96; do
  child=.
  if [[ "$name" == rollout96 ]]; then child=trained96; fi
  until grep -q '"mp4_sha256"' "$child/new-control.json" 2>/dev/null; do
    if grep -q '^Traceback' "$child/baseline.log"; then exit 1; fi
    sleep 5
  done
  bash run_npu.sh "$name" >"npu-$name.log" 2>&1
done
while ! test -s npu-holdout.json; do sleep 5; done
python summary.py
python recheck.py
python package.py
