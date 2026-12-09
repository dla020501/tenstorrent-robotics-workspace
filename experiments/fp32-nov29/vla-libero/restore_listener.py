"""Start the repaired simulator for a previously waiting evaluate() listener, preserving its policy weights."""
from pathlib import Path
import os
import subprocess
import sys
root=Path(__file__).resolve().parent
for pid_text,stem in zip(sys.argv[1::2],sys.argv[2::2]):
    pid=Path('/proc')/pid_text
    fds={os.readlink(f) for f in (pid/'fd').iterdir()}
    pairs=[l.split() for l in Path('/proc/net/unix').read_text().splitlines()]
    sock=next(cols[-1] for cols in pairs if len(cols)>7 and cols[-1].startswith('/tmp/tmp') and cols[-1].endswith('/s') and 'socket:['+cols[6]+']' in fds)
    env={x.split(b'=',1)[0].decode():x.split(b'=',1)[1].decode() for x in (pid/'environ').read_bytes().split(b'\0') if b'=' in x}
    env.update(LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1',REPLAY_SERIES=stem+'-cpu-cpu')
    env.pop('LD_LIBRARY_PATH',None)
    with (root/'logs'/('restored-'+stem+'.log')).open('w') as log:
        proc=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',str(root/'sim.py'),sock,'libero_object'],env=env,stdout=log,stderr=log,start_new_session=True)
    print(stem,proc.pid)
