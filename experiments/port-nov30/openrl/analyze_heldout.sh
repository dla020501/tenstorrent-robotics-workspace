#!/bin/bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
cd "$dir"
while ! test -s heldout-split.json; do
  if grep -q '^Traceback' heldout.log; then exit 1; fi
  sleep 5
done
for mode in primary extended; do
  if [[ "$mode" == extended ]]; then test -s long-tt-96.pt; fi
  taskset -c 50-53 /workspace/workspace/.venv/bin/python -u offline.py "$mode" > "$mode-metrics.log"
done
bash run_npu.sh holdout >npu-holdout.log 2>&1
python recheck.py
