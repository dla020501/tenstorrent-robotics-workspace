"""Native CPU PhysX plus matched CPU or Blackhole high-level policy; persist every first episode."""
from pathlib import Path
import argparse
import hashlib
from multiprocessing.connection import Connection
import json
import socket
import subprocess
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from upper_rollout import act, load_checkpoint, UPPER


@torch.no_grad()
def run(args,model,predict):
    label=getattr(args,'test_label',None) or f'{args.mode}_{args.backend}_{args.weights}'
    a,b=socket.socketpair()
    pipe=Connection(a.detach())
    log=(ROOT/f'{label}_server.log').open('wb')
    proc=subprocess.Popen([str(ROOT/'run38.sh'),'physics_server38.py',str(b.fileno()),str(args.n),str(args.seed)],
                           pass_fds=(b.fileno(),),stdout=log,stderr=subprocess.STDOUT)
    b.close()
    try:
        initial=pipe.recv()
        ob=initial['obs'][:,0].copy()
        orig=initial['origins']
        goals=initial['final'][:,:2]
        std=model.models['policy'].act.action_out.logstd._bias.flatten().exp()
        gen=torch.Generator().manual_seed(5000+args.seed)
        n=args.n
        alive=np.ones(n,bool)
        records=[dict(obs=[],action=[],reward=[],root=[],dof=[],frames_t=[],waypoint=[]) for _ in range(n)]
        rows=[dict(slot=i,seed=args.seed,start_sha256=initial['init'][i],n_envs=n,goal_xy=goals[i].tolist(),
                   obstacle_xy=(initial['root'][i,5:7,:2]-orig[i,:2]).tolist(),origin=orig[i].tolist(),
                   start_m=float(np.linalg.norm(initial['root'][i,2,:2]-orig[i,:2]-goals[i])),
                   closest_m=float('inf'),steps=0,success=False,reason=None) for i in range(n)]
        root,dof=initial['root'],initial['dof']
        wp=initial['obs'][:,0,-2:].copy()
        start=time.monotonic()
        for t in range(args.steps):
            pred=predict(torch.from_numpy(ob.copy()))
            ac=pred+std*torch.randn(pred.shape,generator=gen) if args.mode=='collect' else pred
            ac=ac.numpy().copy()
            for i in np.flatnonzero(alive):
                if t%32==0:
                    z=records[i];z['root'].append(root[i].copy());z['dof'].append(dof[i].copy())
                    z['frames_t'].append(t);z['waypoint'].append(wp[i].copy())
            pipe.send(ac.reshape(n,1,2))
            end=pipe.recv()
            root,dof,wp=end['root'],end['dof'],end['waypoint']
            for i in np.flatnonzero(alive):
                row,z=rows[i],records[i]
                dist=float(np.linalg.norm(root[i,2,:2]-orig[i,:2]-goals[i]))
                if args.mode=='collect' or t%25==0:
                    z['obs'].append(ob[i].copy());z['action'].append(ac[i].copy());z['reward'].append(float(end['reward'][i,0]))
                row['closest_m']=min(row['closest_m'],dist)
                row['final_m']=dist
                row['steps']=t+1
                done=bool(end['done'][i])
                if done or t+1==args.steps:
                    row['success']=bool(end['flags']['finished_buf'][i])
                    row['reason']='goal' if row['success'] else 'physx_timeout' if end['flags']['time_out_buf'][i] else 'official_termination' if done else 'collection_horizon'
                    row['flags']={k:bool(v[i]) for k,v in end['flags'].items()}
                    z['root'].append(root[i].copy());z['dof'].append(dof[i].copy());z['frames_t'].append(t+1);z['waypoint'].append(wp[i].copy())
                    tag=f'{label}_{i}' if args.mode=='eval' else f'collect_cpu_released_{11+i}'
                    z.update(next_obs=end['obs'][i].copy(),done=np.array(done),final=initial['final'][i],origin=orig[i],joint_names=np.asarray(initial['joint_names']))
                    np.savez_compressed(ROOT/f'{tag}.npz',**z)
                    row['data']=f'{tag}.npz'
                    row['wall_s']=time.monotonic()-start
                    (ROOT/f'{tag}.json').write_text(json.dumps(row,indent=2)+'\n')
                    print(label,i,row['steps'],row['reason'],row['start_m'],row['closest_m'],row['final_m'],flush=True)
                    alive[i]=False
            if not np.any(alive): break
            ob=end['obs'][:,0].copy()
            if t%1000==999: print('steps',t+1,'remaining',alive.sum(),int(time.monotonic()-start),'s',flush=True)
        assert all(x['reason']!='collection_horizon' for x in rows) if args.mode=='eval' else True
    finally:
        if proc.poll() is None:
            try: pipe.send(None)
            except (BrokenPipeError,EOFError): pass
        pipe.close()
        status=proc.wait(timeout=40)
        log.close()
        if status:raise RuntimeError(f'Native worker exited {status}, see {label}_server.log')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('backend',choices=['cpu','tt'])
    p.add_argument('mode',choices=['eval','collect'])
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--test-label')
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--steps',type=int,default=8002)
    p.add_argument('--weights',choices=['released','updated_cpu','resident_cpu','resident_xla','old_hybrid','resident_safe','resident_cpu_primitive','resident_xla_primitive'],default='released')
    args=p.parse_args()
    torch.set_num_threads(1)
    m=load_checkpoint(UPPER)
    if args.weights!='released':
        m.models['policy'].load_state_dict(torch.load(ROOT/f'{args.weights}.pt',weights_only=True)['policy'])
    dev=None
    if args.backend=='tt':
        import ttnn
        from upper_tt import ActorTT
        dev=ttnn.open_device(device_id=0)
        predict=ActorTT(m.models['policy'],dev).forward
    else:predict=lambda obs:act(m,obs)
    try:run(args,m,predict)
    finally:
        if dev is not None: ttnn.close_device(dev)


if __name__=='__main__': main()
