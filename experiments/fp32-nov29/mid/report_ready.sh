#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
for required in author_runs/author-xla-trained-xla-seed0-parity.json eval-original-xla.json; do
  until [[ -f "$required" && -f media/index.json ]]; do sleep 2; done
  "$MAPUSH_FORGE_PYTHON" aggregate.py
  "$MAPUSH_FORGE_PYTHON" pack.py
done
