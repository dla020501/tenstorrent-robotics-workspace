"""Rebuild the verified aggregate only when a capture or replay result changes."""
from pathlib import Path
import subprocess
import sys
import time
root = Path(__file__).resolve().parent
last = None
while True:
    state = tuple(sorted((p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in (root/'outputs').glob('*.json')))
    if state != last:
        subprocess.run([sys.executable, str(root/'build_manifest.py')], check=True)
        last = state
    if len(list((root/'outputs').glob('*.capture.json'))) == 22:
        import json
        if len(json.loads((root/'manifest.json').read_text())) == 22:break
    time.sleep(20)
