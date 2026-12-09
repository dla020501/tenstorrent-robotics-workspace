#!/bin/bash
set -eu
cd "$(dirname "$0")"
test -s fixed-inputs.json
./run.sh author_updated.py original xla > logs/author-original-xla.log 2>&1
./run.sh evaluate.py original xla > logs/original-xla-eval.log 2>&1
