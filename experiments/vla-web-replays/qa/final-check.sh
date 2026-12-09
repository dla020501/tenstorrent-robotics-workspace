#!/bin/bash
set -eu
qa=/data/s2/minseok/vla-web-replays/qa
project=/workspace/workspace/outputs/vla-web
# The last four original cells are produced by one atomic manifest writer.
until python3 -c 'import json; from pathlib import Path; m=json.loads(Path("/data/s2/minseok/vla-web-replays/openrl/manifest.json").read_text()); raise SystemExit(len(m)!=22)'; do sleep 8; done
python3 "$project/generate.py"
python3 "$qa/validate.py"
python3 "$qa/cross_matrix.py" --complete
bash "$qa/check_browser.sh" --all
