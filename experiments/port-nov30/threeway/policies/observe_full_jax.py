"""Apply a seven-minute execution bound only to our full-policy JAX device process and record live IPC/device evidence."""
from pathlib import Path
import os,time,json,signal
D=Path(__file__).resolve().parent
def getproc():
    for p in Path('/proc').iterdir():
        if p.name.isdecimal():
            try:
                cmd=(p/'cmdline').read_bytes().split(b'\0')
                if cmd[0]==b'/opt/venvs/blacksmith/bin/python' and b'native' in cmd and any(q.endswith(b'/octo_full.py') for q in cmd):return p
            except (FileNotFoundError,PermissionError):pass
proc=getproc()
if not proc:raise SystemExit
clock=os.sysconf('SC_CLK_TCK');start=float((proc/'stat').read_text().split(')')[-1].split()[19])/clock
def elapsed():return float(Path('/proc/uptime').read_text().split()[0])-start
limit=420
def hardware():
    nodes=sorted(set(str(x.resolve()) for x in (proc/'fd').iterdir() if str(x.resolve()).startswith('/dev/tenstorrent/')))
    assert nodes==['/dev/tenstorrent/29'],nodes
    num=os.stat(nodes[0]).st_rdev;path=Path(f'/sys/dev/char/{os.major(num)}:{os.minor(num)}').resolve().parents[1]
    def read(p):return dict(bdf=p.name,width=(p/'current_link_width').read_text().strip(),speed=(p/'current_link_speed').read_text().strip())
    return dict(nodes=nodes,endpoint=read(path),upstream=read(path.parent))
hw=hardware();(D/'work/full-jax-live.json').write_text(json.dumps(hw,indent=2))
while proc.exists() and elapsed()<limit:time.sleep(2.)
if not proc.exists():raise SystemExit
cmd=(proc/'cmdline').read_bytes()
assert b'octo_full.py' in cmd and b'native' in cmd
logs=(D/'logs/octo-full-native').read_text();err=[x for x in logs.splitlines() if 'TT_FATAL' in x and 'tilize_with_val_padding' in x]
report=json.loads((D/'results/octo-full-cpu.json').read_text());report.pop('loss',None);report.pop('error',None)
report.update(arm='native',status='timeout',seconds=round(elapsed(),2),limit_seconds=limit,pcie_external=hw,phase='Compiling or executing unmodified Flax transformer + denoiser. No output synchronised by deadline.',last_runtime_errors=err[-3:])
os.kill(int(proc.name),signal.SIGTERM)
for _ in range(15):
    if not proc.exists():break
    time.sleep(1)
if proc.exists() and b'octo_full.py' in (proc/'cmdline').read_bytes():os.kill(int(proc.name),signal.SIGKILL)
(D/'results/octo-full-native.json').write_text(json.dumps(report,indent=2));print(report['status'],report['seconds'])
