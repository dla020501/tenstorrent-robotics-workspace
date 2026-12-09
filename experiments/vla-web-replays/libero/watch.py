from pathlib import Path
import subprocess,time
root=Path(__file__).resolve().parent
prev=None
for _ in range(180):
    graph=tuple(sorted((f.name,f.stat().st_mtime_ns) for f in (root/'results').glob('*.json')))
    completed=tuple(sorted(f.name for f in (root/'clips').glob('*.json')))
    key=(graph,completed)
    if key!=prev:
        p=subprocess.run(['python3',str(root/'validate.py')],capture_output=True,text=True)
        if p.returncode:print(p.stderr,flush=True)
        else:prev=key
    time.sleep(18)
