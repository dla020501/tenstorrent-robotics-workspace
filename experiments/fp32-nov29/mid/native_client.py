"""Bridge to the original Py3.8 Isaac runtime from Py3.12 TTNN. No simulator calls execute on the NPU."""
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
class NativeBatch:
    def __init__(self, seed,n,label):
        self.n=n; self.seed=seed
        a,b=socket.socketpair()
        self.pipe=Connection(a.detach())
        self.log=(ROOT/'native_runs'/f'{label}-seed{seed}.log').open('wb')
        cmd='source "$1"; exec python -u "$2" "$3" "$4" "$5"'
        self.proc=subprocess.Popen(['bash','-c',cmd,'bash',str(ROOT/'native_runtime.sh'),str(ROOT/'native/server.py'),str(b.fileno()),str(n),str(seed)],
                    pass_fds=(b.fileno(),),stdout=self.log,stderr=subprocess.STDOUT)
        b.close()
        self.initial=self.pipe.recv()
    def step(self,actions):
        self.pipe.send(np.asarray(actions,dtype=np.float32).reshape(self.n,2,3))
        return self.pipe.recv()
    def close(self):
        self.pipe.send(None)
        self.pipe.close()
        status=self.proc.wait(timeout=30)
        self.log.close()
        if status:raise RuntimeError(f'Native worker exited with status {status}')
