#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tmp logs cache data native_runs author_runs media
./run.sh resident_ppo.py cpu native-batch-cpu.pt strict-cpu
./run.sh resident_ppo.py xla native-batch-cpu.pt strict-xla
for b in cpu xla; do cp "data/strict-$b-trained.pt" "data/$b-trained.pt"; done
echo '{"replay":true}' > strict-ready.json
./run.sh fixed_inputs.py xla
cp fixed-inputs.json strict-fixed-inputs.json
for t in cpu xla original; do
  for b in cpu xla; do
    tag=$t; if [[ "$b" == cpu && "$t" != original ]]; then tag=strict-$t; fi
    ./run.sh evaluate.py "$tag" "$b"
    ./run.sh author_updated.py "$tag" "$b"
  done
done
source env.sh
"$MAPUSH_FORGE_PYTHON" paired_video.py
"$MAPUSH_FORGE_PYTHON" aggregate.py
