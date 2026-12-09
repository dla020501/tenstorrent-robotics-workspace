"""Reconnect an awaiting live policy to a simulator after an import failure. No simulator step ran before this repair."""
import os,re,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
jobs={704979:('groot','libero_object'),704996:('octo','libero_object'),705001:('smol','libero_spatial'),736604:('dream-cpu-cpu','libero_object'),736606:('dream-cpu-tt','libero_object'),736610:('dream-tt-cpu','libero_object'),736611:('dream-tt-tt','libero_object')}
net={v[-2]:v[-1] for ln in Path('/proc/net/unix').read_text().splitlines() if len(v:=ln.split())==8 and v[3]=='00010000'}
def run(item):
    pid,(series,suite)=item
    fd=Path('/proc')/str(pid)/'fd'
    owned={os.readlink(f).removeprefix('socket:[').removesuffix(']') for f in fd.iterdir() if f.exists()}
    sock,=[net[x] for x in owned&net.keys() if net[x].endswith(('.sim','/s'))]
    env=dict(os.environ,REPLAY_SERIES=series,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
    env.pop('LD_LIBRARY_PATH',None)
    print(series,sock,flush=True)
    with open('logs/'+series+'-resumesim.log','w') as f:
        return subprocess.call(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',('sim_dream.py' if series.startswith('dream') else 'sim.py'),sock,suite],stdout=f,stderr=subprocess.STDOUT,env=env)
with ThreadPoolExecutor(max_workers=len(jobs)) as p:print(list(p.map(run,jobs.items())))
