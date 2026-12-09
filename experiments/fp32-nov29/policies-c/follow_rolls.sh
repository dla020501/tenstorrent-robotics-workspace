#!/bin/bash
set -eu
cd "$(dirname "$0")"
until [[ -f records/dexvla-transfer-roll.json && -f records/divla-transfer-roll.json ]]; do sleep 5; done
while true; do
 python live_hardware.py
 n=$(python - <<'PY'
import json
from pathlib import Path
r=Path('records')
print(sum(len(json.loads((r/(s+'-transfer-roll.json')).read_text())) for s in ('dexvla','divla'))+len(list(r.glob('edge-roll-*.json'))))
PY
)
 if [[ "${previous:-0}" != "$n" ]]; then python assemble.py; fi
 previous=$n
 if [[ "$n" == 12 ]]; then break; fi
 sleep 25
done
