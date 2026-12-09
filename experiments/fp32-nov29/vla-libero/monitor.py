from pathlib import Path
import subprocess,sys,time,json
r=Path(__file__).parent.resolve()
old=None
while True:
    try:
        paths=sorted((r/'results').glob('*.json'))
        state=tuple((p.name,p.stat().st_mtime_ns) for p in paths)
        if state!=old:
            subprocess.run([sys.executable,str(r/'summarize.py')],check=True)
            old=state
            if len(json.loads((r/'manifest.json').read_text()))==16:break
    except (json.JSONDecodeError,subprocess.CalledProcessError):
        pass
    time.sleep(15)
