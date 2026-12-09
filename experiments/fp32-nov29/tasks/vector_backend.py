import os,sys,time,atexit,tempfile,subprocess
from pathlib import Path
from multiprocessing.connection import Client
from collections import Counter
import torch
from tt_smolvla.tt_backend import TTLinear
class TTBackend:
    def __init__(self,device_ids=None):
        self.enabled=True;self.counts=Counter();self.cache={};self.seconds=Counter()
        self.work=Path(os.environ['FP32_RUN']);self.work.mkdir(exist_ok=True)
        self.sock=f'/tmp/fp32-n29-{os.getpid()}.sock'
        self.proc=None;self.con=None
        atexit.register(self.close)
    def start(self):
        env=dict(os.environ)
        for key in ['PYTHONPATH','LD_LIBRARY_PATH','TT_METAL_HOME','TT_METAL_RUNTIME_ROOT']:env.pop(key,None)
        for key,name in [('TMPDIR','tmp'),('TT_METAL_CACHE','cache')]:
            path=self.work/name;path.mkdir(exist_ok=True);env[key]=str(path)
        env.update(PJRT_DEVICE='TT',XLA_STABLEHLO_COMPILE='1')
        log=(self.work/'worker.log').open('w')
        self.proc=subprocess.Popen([os.environ.get('TT_WORKER_PYTHON', '/opt/venvs/forge/bin/python'),'-u',str(Path(__file__).with_name('worker.py')),self.sock,str(self.work)],cwd=self.work,env=env,stdout=log,stderr=log)
        log.close()
        for _ in range(1200):
            if self.proc.poll() is not None:raise RuntimeError('worker exited during startup')
            if os.path.exists(self.sock):break
            time.sleep(.1)
        self.con=Client(self.sock)
    def mm(self,left,right,*,transpose_left=False,transpose_right=False,weight=None,phase='forward'):
        a=left.T if transpose_left else left;b=right.T if transpose_right else right
        assert a.dtype==b.dtype==torch.float32
        if not self.enabled:return a@b
        if self.con is None:self.start()
        self.con.send((a.detach().contiguous().numpy(),b.detach().contiguous().numpy()))
        v=torch.from_numpy(self.con.recv());self.counts[phase]+=1;return v
    def close(self):
        if self.con:
            try:self.con.send(None)
            except OSError:pass
            self.con.close();self.con=None
        if self.proc:self.proc.wait(timeout=45);self.proc=None
