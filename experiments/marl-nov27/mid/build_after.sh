#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
while ! test -s author_runs/author-original-trained-xla-seed0-parity.json || ! test -s eval-original-xla.json || ! test -s media/index.json || ! test -s fixed-inputs.json; do sleep 3; done
"$MAPUSH_FORGE_PYTHON" summarize_resident.py
"$MAPUSH_FORGE_PYTHON" package.py
