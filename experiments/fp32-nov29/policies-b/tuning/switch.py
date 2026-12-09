"""When both equivalent graphs pass, retire partial original trajectories and start fresh full episodes on the same assigned chips."""
import os,json,time,signal,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
tr=sys.argv[1];chip={'cpu':'7','tt':'5'}[tr]
def data(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,ValueError):return {}
def wait(check,deadline):
    while not check():
        if time.monotonic()>deadline:raise TimeoutError('check not ready')
        time.sleep(2)
deadline=time.monotonic()+900
wait(lambda:all(data(R/'results'/f'smol_fast_fixed_{m}.json').get('identical_to_original_npu') for m in ('cpu','tt')),deadline)
oldpath=R/'results'/f'smol_full_progress_{tr}_tt.json'
wait(lambda:bool(data(oldpath).get('replans')),deadline)
for entry in Path('/proc').glob('[0-9]*'):
    try:
        if entry.joinpath('cwd').resolve()!=R:continue
        cmd=entry.joinpath('cmdline').read_bytes().split(b'\0')
        if cmd[-3:-1]!=[b'smol_full_roll_npu.py',tr.encode()]:continue
        if b'FP32_VECTOR_FAST=1' in entry.joinpath('environ').read_bytes().split(b'\0'):continue
        if not Path(cmd[0].decode()).name.startswith('python'):continue
        pid=int(entry.name)
        print('validated fixed old/new bit matches; captured prior trajectory',len(data(oldpath)['replans']),'replans. Re-running from same reset; interrupt own slow reference pid',pid,flush=True)
        os.kill(pid,signal.SIGINT);break
    except (FileNotFoundError,PermissionError,ValueError):continue
else:raise RuntimeError('slow process not found')
dir=R/f'smol-full-roll-fast-{tr}-tt';dir.mkdir(exist_ok=True)
env=dict(os.environ,FP32_VECTOR_FAST='1',FP32_RUN=str(dir))
with (R/'logs'/f'smol-full-fast-{tr}-tt.log').open('wb') as f:
    subprocess.run(['flock','-w','240',f'/tmp/ttrl-locks/chip{chip}.lock',R/'run.sh',chip,f'smol-full-fast-{tr}-tt','smol_full_roll_npu.py',tr],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
