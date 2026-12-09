import os,json
from pathlib import Path
root=Path(__file__).resolve().parent;out=root/'records/active-chip-mapping.json'
record=json.loads(out.read_text()) if out.exists() else {}
for proc in Path('/proc').glob('[0-9]*'):
 try:
    cmd=(proc/'cmdline').read_bytes().replace(b'\x00',b' ').decode()
    if str(root/'worker.py') not in cmd or not cmd.startswith('/opt/venvs/forge/bin/python -u'):continue
    environ=dict(e.split(b'=',1) for e in (proc/'environ').read_bytes().split(b'\0') if b'=' in e);mask=environ[b'TT_VISIBLE_DEVICES'].decode()
    ids=[]
    for f in (proc/'fd').iterdir():
        try:
            path=os.readlink(f)
            if path.startswith('/dev/tenstorrent/'):ids.append(path.removeprefix('/dev/tenstorrent/'))
        except OSError:pass
    if ids:record[mask]=dict(physical_nodes=sorted(set(ids)),worker_path=cmd.split()[-1],pid=int(proc.name))
 except (OSError,KeyError):pass
out.write_text(json.dumps(record,indent=2))
