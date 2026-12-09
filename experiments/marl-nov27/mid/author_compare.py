"""Run the authors' 300-env calculator; record all first outcomes and optional per-observation TT parity."""
import sys
import subprocess
import socket
from multiprocessing.connection import Connection
from pathlib import Path
import torch
import numpy as np
from mapush_policy import WEIGHTS,Policy
from tt_backend import TTBackend
from run_experiment import ROOT,save_json

def run(kind,seed):
    tag=f'author-{kind}-seed{seed}'
    b=TTBackend(0) if kind=="tt" else None
    try:
        model=Policy(backend=b) if b else None
        if b:
            p,c=socket.socketpair()
            pipe=Connection(p.detach())
            fd=c.fileno()
        else:fd=-1
        threads,subscenes=(8,4) if seed==1 else (0,0)
        if kind=="cpu-unpartitioned":subscenes=0
        cli=['--task','go1push_mid','--num_envs','300','--seed',str(seed),'--algo','ppo','--checkpoint',str(WEIGHTS),
             '--test_mode','calculator','--sim_device','cpu','--pipeline','cpu','--rl_device','cpu','--num_threads',str(threads),'--subscenes',str(subscenes),'--headless']
        shim='source "$1"; shift; export OMP_NUM_THREADS=4 WANDB_MODE=disabled; exec python -u "$@"'
        with (ROOT/'author_runs'/f'{tag}.log').open('wb') as f:
            proc=subprocess.Popen(['bash','-c',shim,'bash',str(ROOT/'native_runtime.sh'),str(ROOT/'native/author_instrument.py'),kind,str(fd),*cli],
                                  pass_fds=(fd,) if b else (),stdout=f,stderr=subprocess.STDOUT)
            if b:
                c.close()
                n=0; raw_sum=0.;raw_max=0.;cmd_sum=0.;cmd_max=0.
                while True:
                    msg=pipe.recv()
                    if msg is None:break
                    obs,ref=msg
                    with torch.no_grad():a=model.mean(torch.from_numpy(obs.reshape(-1,8))).numpy().reshape(ref.shape)
                    pipe.send(a)
                    err=np.abs(ref-a)
                    cmd=np.abs(np.clip(ref*.5,-1,1)*.5-np.clip(a*.5,-1,1)*.5)
                    n+=err.size;raw_sum+=float(err.astype('float64').sum());cmd_sum+=float(cmd.astype('float64').sum())
                    raw_max=max(raw_max,float(err.max()));cmd_max=max(cmd_max,float(cmd.max()))
                pipe.close()
                save_json(ROOT/'author_runs'/f'{tag}-parity.json',dict(actions=n//3,action_components=n,raw_mae=raw_sum/n,raw_max_abs=raw_max,
                             command_mae=cmd_sum/n,command_max_abs=cmd_max,tt=b.statistics()))
            if proc.wait()!=0:raise RuntimeError(f'{tag} failed, see native log')
    finally:
        if b:b.close()

if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],int(sys.argv[2]))
