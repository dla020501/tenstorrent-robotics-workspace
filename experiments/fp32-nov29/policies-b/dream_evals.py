"""Four independent DreamVLA and LIBERO worlds, with two clients serializing requests on one Blackhole worker."""
import os
from pathlib import Path
import socket
import sys
import subprocess
import threading
import tempfile
from multiprocessing.connection import Listener
from concurrent.futures import ThreadPoolExecutor
import torch
from vector_backend import TTBackend

def main():
    base=Path(__file__).resolve().parent
    backend=TTBackend()
    lock=threading.Lock()
    def client(con):
        with con:
            while True:
                req=con.recv()
                if req is None:return
                x,w=(torch.from_numpy(a) for a in req)
                with lock:y=backend.mm(x,w)
                con.send(y.numpy())
    with tempfile.TemporaryDirectory() as tmp:
        addr=tmp+'/s'
        with Listener(addr) as listener:
            def accept():
                for _ in range(2):
                    conn=listener.accept()
                    threading.Thread(target=client,args=(conn,),daemon=True).start()
            threading.Thread(target=accept,daemon=True).start()
            def run(row):
                tr,ev=row
                env=dict(os.environ, FP32_SHARED_SOCKET=addr)
                label=f'dream-{tr}-{ev}'
                with (base/'logs'/f'{label}.log').open('wb') as f:
                    rc=subprocess.call([base/'run.sh','6',label,'dream_retrained.py',tr,ev],env=env,stdout=f,stderr=subprocess.STDOUT)
                if rc:raise RuntimeError((tr,ev,rc))
            try:
                with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,[(tr,ev) for tr in ['cpu','tt'] for ev in ['cpu','tt']]))
            finally:backend.close()
if __name__=='__main__':main()
