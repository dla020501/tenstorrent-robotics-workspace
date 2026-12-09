"""End only this capture session's abandoned startup attempts after their grace period."""
import json, os, signal, time
from pathlib import Path
base=Path(__file__).resolve().parent
records=[(2831151, str(base/'jepa-tt/policy.sock'),base/'jepa-tt/device.json'),
         (2845966, str(base/'jepa-native/policy.sock'),base/'jepa-native/device.json'),
         (2845955,'hopper_record.py',base/'hopper.json')]
diag={}
def identified(pid,pattern):
    p=Path('/proc')/str(pid)
    if not p.exists() or p.stat().st_uid!=os.getuid():return False
    args=(p/'cmdline').read_bytes().decode().split('\0')
    return pattern in args and (pattern!='hopper_record.py' or Path(os.readlink(p/'cwd'))==base)
for pid,tag,ready in records:
    if not identified(pid,tag) or ready.exists():continue
    p=Path('/proc')/str(pid)
    diag[str(pid)]=dict(command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(),elapsed_ticks=(p/'stat').read_text().split()[21],status='startup without a completed evaluation')
(base/'retired-startups.json').write_text(json.dumps(diag,indent=2))
# The longest launch had a 2,600 second guard. Wait along with it.
ticks=os.sysconf(os.sysconf_names['SC_CLK_TCK'])
for pid,tag,ready in records:
    if str(pid) not in diag:continue
    lifetime=2605 if 'jepa-native' in tag else 1800
    while identified(pid,tag) and not ready.exists():
        age=float(Path('/proc/uptime').read_text().split()[0])-int(diag[str(pid)]['elapsed_ticks'])/ticks
        if age>=lifetime:break
        time.sleep(2)
    if not identified(pid,tag) or ready.exists():continue
    os.kill(pid,signal.SIGTERM)
    for _ in range(30):
        if not identified(pid,tag) or ready.exists():break
        time.sleep(1)
    if identified(pid,tag) and not ready.exists():os.kill(pid,signal.SIGKILL)
