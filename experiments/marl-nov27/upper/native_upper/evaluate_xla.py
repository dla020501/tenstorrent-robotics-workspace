"""Cross both PPO checkpoints on direct TT-XLA, and save same-observation parity."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from threading import Lock
from types import SimpleNamespace
from pathlib import Path
import json,socket,subprocess
import numpy as np
import torch
from eval_native import ROOT,UPPER,load_checkpoint,run
from upper_rollout import act
from upper_replay import metrics


def main():
    torch.set_num_threads(1)
    sock,child=socket.socketpair()
    conn=Connection(sock.detach())
    log=(ROOT.parent/'logs/xla_server.log').open('wb')
    worker=subprocess.Popen([str(ROOT.parent/'xla.sh'),'native_upper/xla_serve.py',str(child.fileno())],pass_fds=(child.fileno(),),stdout=log,stderr=subprocess.STDOUT)
    child.close()
    lock=Lock()
    models={}
    def infer(tag,x):
        with lock:
            conn.send((tag,x.numpy()))
            y=conn.recv()
        return torch.from_numpy(y)
    try:
        xn=torch.from_numpy(np.load(ROOT/'fixed_observations.npz')['obs'])
        results={}
        for w in ['updated_cpu','old_hybrid','resident_cpu_primitive','resident_xla_primitive']:
            m=load_checkpoint(UPPER)
            m.models['policy'].load_state_dict(torch.load(ROOT/f'{w}.pt',weights_only=True)['policy'])
            models[w]=m
            with torch.no_grad():
                cpu=act(m,xn)
                y=torch.cat([infer(w,x) for x in xn.split(4)])
                d=((y*.5).clamp(-1,1)-(cpu*.5).clamp(-1,1))*torch.tensor([7.,5.5])
                results[w]=dict(action=metrics(cpu,y),subgoal_mean_m=d.norm(dim=1).mean().item(),subgoal_max_m=d.norm(dim=1).max().item())
                np.savez_compressed(ROOT/f'parity_xla_{w}.npz',cpu=cpu.numpy(),xla=y.numpy())
        (ROOT.parent/'parity_xla.json').write_text(json.dumps(dict(n=len(xn),weights=results),indent=2)+'\n')
        def run_one(wseed):
            w,seed=wseed
            args=SimpleNamespace(mode='eval',backend='xla',weights=w,seed=seed,n=4,steps=8002,test_label=f'seed{seed}_xla_{w}')
            return run(args,models[w],lambda x:infer(w,x))
        cases=[(w,s) for w in ['resident_cpu_primitive','resident_xla_primitive'] for s in [2026,4027]]
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run_one,cases))
    finally:
        if worker.poll() is None:conn.send(None)
        conn.close()
        status=worker.wait(timeout=30)
        log.close()
        if status:raise RuntimeError(f'XLA inference server exited {status}')
if __name__=='__main__':main()
