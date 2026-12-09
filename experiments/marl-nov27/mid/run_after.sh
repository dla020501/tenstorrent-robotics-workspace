#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python - <<'PY'
import json
v=json.load(open('xla-training.json'))
assert not v['counters']['fallback_ops'] and not v['counters']['aten'] and v['all_parameters_finite']
PY
./run.sh evaluate.py xla cpu > logs/xla-cpu-eval.log 2>&1 &
cpu_eval=$!
./run.sh author_updated.py xla cpu > logs/author-xla-cpu.log 2>&1 &
cpu_author=$!
./run.sh evaluate.py cpu xla > logs/cpu-xla-eval.log 2>&1
./run.sh evaluate.py xla xla > logs/xla-xla-eval.log 2>&1
./run.sh author_updated.py xla xla > logs/author-xla-xla.log 2>&1
./run.sh author_updated.py cpu xla > logs/author-cpu-xla.log 2>&1
./run.sh online.py xla > logs/online-collection.log 2>&1
./run.sh resident_ppo.py xla native-batch-online.pt online > logs/online-training.log 2>&1
./run.sh evaluate.py online xla > logs/online-xla-eval.log 2>&1
wait "$cpu_eval"
wait "$cpu_author"
