#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
until [[ -s xla-training.json ]]; do sleep 1; done

mkdir -p diagnostic
cp logs/{loss,backward,adam}-xla.mlir diagnostic/
cp xla-training.json cpu-training.json pilot_resident_ppo.py diagnostic/
for t in cpu xla; do cp "data/$t-trained.pt" "diagnostic/$t-trained.pt"; done
./run.sh resident_ppo.py cpu native-batch-cpu.pt strict-cpu > logs/strict-cpu.log 2>&1 &
c=$!
./run.sh resident_ppo.py xla native-batch-cpu.pt strict-xla > logs/strict-xla.log 2>&1
wait "$c"
source env.sh
"$MAPUSH_FORGE_PYTHON" - <<'PY'
import json,torch,shutil
from pathlib import Path
comparison={}
for t in ('cpu','xla'):
    prev=torch.load(f'diagnostic/{t}-trained.pt',weights_only=True)
    new=torch.load(f'data/strict-{t}-trained.pt',weights_only=True)
    comparison[t]=max((new[n]-a).abs().max().item() for n,a in prev.items())
    if t=='cpu': assert comparison[t]==0.,comparison
    shutil.copy2(f'data/strict-{t}-trained.pt',f'data/{t}-trained.pt')
Path('strict-ready.json').write_text(json.dumps({'max_parameter_difference_new_comparison_literals_vs_pilot':comparison}))
PY
