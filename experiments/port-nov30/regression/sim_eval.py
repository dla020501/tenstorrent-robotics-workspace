import os,time,subprocess,tempfile,sys,hashlib
from pathlib import Path
from multiprocessing.connection import Listener
def evaluate(action,suite):
    root=Path(__file__).parent
    with tempfile.TemporaryDirectory(dir='/tmp') as d:
        sock=d+'/s'
        senv=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
        senv.pop('LD_LIBRARY_PATH',None)
        with Listener(sock) as listen, open(root/'logs'/('sim-'+str(os.getpid())+'.log'),'a') as log:
            sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',root/'sim.py',sock,suite],env=senv,stdout=log,stderr=subprocess.STDOUT)
            try:
                with listen.accept() as conn:
                    conn.send('start')
                    n=0;start=time.monotonic()
                    while True:
                        row=conn.recv()
                        if row[0]=='done':break
                        if n==0: digest=hashlib.sha256(b''.join(x.tobytes() for x in row[2:])).hexdigest()
                        a=action(*row[1:]);conn.send(a.tolist());n+=1
                    conn.send('stop')
                    if sim.wait(timeout=40):raise RuntimeError('LIBERO recorder failed')
                    return {'success':row[1],'steps':row[2],'calls':n,'initial_observation_sha256':digest,'seconds':time.monotonic()-start}
            finally:
                sim.terminate();sim.wait()
