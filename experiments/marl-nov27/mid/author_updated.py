"""Run original OpenRL's 300-env evaluator for a selected updated checkpoint."""
import subprocess,socket,sys
from multiprocessing.connection import Connection
import numpy as np
import torch
from resident_ppo import ROOT,save
from evaluate import Evaluator
from mapush_policy import WEIGHTS

def main(trainer,dev):
    label=f'{trainer}-trained-{dev}'
    seed=0
    ckpt=WEIGHTS if trainer=='original' else ROOT/'data'/f'{trainer}-openrl-eval.pt'
    shim='source "$1"; shift; export OMP_NUM_THREADS=4 WANDB_MODE=disabled; exec python -u "$@"'
    if not ckpt.exists():
        subprocess.run(['bash','-c',shim,'bash',str(ROOT/'native_runtime.sh'),str(ROOT/'native/export_updated.py'),trainer],check=True)
    evaluator=Evaluator(trainer,dev) if dev=='xla' else None
    if evaluator:
        a,b=socket.socketpair();pipe=Connection(a.detach());fd=b.fileno()
    else:fd=-1
    cmd=['bash','-c',shim,'bash',str(ROOT/'native_runtime.sh'),str(ROOT/'native/author_instrument.py'),label,str(fd),
         '--task','go1push_mid','--num_envs','300','--seed','0','--algo','ppo','--checkpoint',str(ckpt),
         '--test_mode','calculator','--sim_device','cpu','--pipeline','cpu','--rl_device','cpu','--num_threads','0','--subscenes','0','--headless']
    tag='author-'+label+'-seed0'
    with (ROOT/'author_runs'/f'{tag}.log').open('wb') as log:
        proc=subprocess.Popen(cmd,pass_fds=(fd,) if evaluator else (),stdout=log,stderr=subprocess.STDOUT)
        if evaluator:
            b.close()
            count=0;rawsum=0.;cmdsum=0.;cmdmax=0.
            while True:
                msg=pipe.recv()
                if msg is None:break
                obs,ref=msg
                new=evaluator.mean(torch.from_numpy(np.asarray(obs)).reshape(-1,8)).numpy().reshape(ref.shape)
                pipe.send(new)
                delta=np.abs(np.clip(new*.5,-1,1)*.5-np.clip(ref*.5,-1,1)*.5)
                count+=delta.size;rawsum+=float(np.abs(new-ref).astype('float64').sum());cmdsum+=float(delta.astype('float64').sum());cmdmax=max(cmdmax,float(delta.max()))
                if count%(100*600*3)==0: print(tag,count//1800,"policy steps",flush=True)
            pipe.close();save(f'author_runs/{tag}-parity.json',dict(action_components=count,raw_mae=rawsum/count,command_mae=cmdsum/count,command_max=cmdmax,counters=evaluator.engine.counters()))
        assert proc.wait()==0,tag
if __name__=='__main__':main(*sys.argv[1:])
