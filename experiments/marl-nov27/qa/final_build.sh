#!/usr/bin/env bash
set -euo pipefail
study=/data/s2/minseok/marl-nov27
qa="$study/qa"
while ! test -s "$study/mid/downloads.json" || ! test -s "$study/mid/result.json" || ! test -s "$study/mid/eval-original-xla.json"; do sleep 3; done
cd /workspace/workspace/outputs/vla-web
python "$qa/baseline_text.py"
python "$qa/transfer.py"
python "$qa/assemble.py" > "$qa/assemble-final.log"
python "$qa/publish_text.py"
python generate.py > "$qa/build-final.log" 2>&1
python "$qa/verify27.py" > "$qa/metrics-final.log"
