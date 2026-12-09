"""Run first physical episodes with an identical FP32 vector actor on CPU or TT-XLA."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import argparse
import json
import socket
import subprocess
import sys
import torch
from eval_native import ROOT, UPPER, load_checkpoint, run
sys.path.insert(0,str(ROOT.parent))
from vector_ops import network

def main():
    p=argparse.ArgumentParser()
    p.add_argument('backend',choices=['cpu','xla'])
    p.add_argument('weights',nargs='+',choices=['resident_cpu_vector','resident_xla_vector'])
    a=p.parse_args()
    torch.set_num_threads(1)
    bun=torch.load(ROOT.parent/'input.pt',weights_only=True)
    names=bun['policy']['names']
    models={}
    params={}
    for weight in a.weights:
        m=load_checkpoint(UPPER)
        state=torch.load(ROOT/f'{weight}.pt',weights_only=True)['policy']
        m.models['policy'].load_state_dict(state)
        models[weight]=m
        params[weight]=[state[k] for k in names]
    pipe=None;server=None;log=None
    lock=Lock()
    if a.backend=='xla':
        s1,s2=socket.socketpair()
        pipe=Connection(s1.detach())
        log=(ROOT.parent/'logs/xla_inference.log').open('wb')
        server=subprocess.Popen([str(ROOT.parent/'xla.sh'),'native_upper/vector_serve.py',str(s2.fileno())],
                                pass_fds=(s2.fileno(),),stdout=log,stderr=subprocess.STDOUT)
        s2.close()
    def episode(case):
        w,seed=case
        opts=SimpleNamespace(mode='eval',backend=a.backend,weights=w,seed=seed,n=4,steps=8002,test_label=f'seed{seed}_{a.backend}_{w}')
        def infer(x):
            if pipe is None:
                with torch.no_grad():return network(x,params[w])
            with lock:
                pipe.send((w,x.numpy()));y=pipe.recv()
            return torch.from_numpy(y)
        return run(opts,models[w],infer)
    try:
        jobs=[(w,s) for w in a.weights for s in (2026,4027)]
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(episode,jobs))
    finally:
        if server is not None:
            if server.poll() is None:pipe.send(None)
            pipe.close()
            exitcode=server.wait(timeout=30);log.close()
            if exitcode:raise RuntimeError(f'XLA actor server returned {exitcode}')
if __name__=='__main__':main()
