#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source env.sh
while [[ ! -s author_runs/author-cpu-trained-xla-seed0.json || ! -s author_runs/author-strict-cpu-trained-cpu-seed0.json ]]; do sleep 2; done
"$MAPUSH_FORGE_PYTHON" paired_video.py
