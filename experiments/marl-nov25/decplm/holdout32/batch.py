"""Vectorize CPU PhysX trajectories. Each policy call retains its two-robot input on CPU.

The XLA inference process pads and batches independent two-robot requests. Padding is
excluded on return. Optional overlapping seeds check batching against the main study.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from decplm_mujoco.paths import ROOT, OUTPUTS, LOW_EXPORTED
sys.path.append(str(ROOT/'.venv-physx/lib/python3.12/site-packages'))
from decplm_mujoco.backend import Backend
from decplm_mujoco.policy import load_policy, load_locomotion
from decplm_mujoco.experiments.evaluate_physx_reference import run_episode
from decplm_mujoco.report import atomic_json

SCENE=OUTPUTS/'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def play(args, actor, lower, statistics, devices):
    destination=args.output/f'{args.training}--{args.backend}'/str(args.seed)
    params=argparse.Namespace(seed=args.seed,output=destination,command=[0.,0.,0.,.2],no_low_noise=False,
        scene=SCENE,high_noise='released_finetune',pose_mode='continuous',domain_randomization=True,
        initial_jitter=True,monitor_collisions=True,random_commands=True,move_after=5.,
        seconds=14.,no_render=True,backend=args.backend)
    result=run_episode(params,actor,lower,statistics,devices)
    with np.load(destination/'policy_io.npz') as io:
        first=np.ascontiguousarray(io['actor_inputs'][0],dtype='<f4')
    result.update(policy=args.training,policy_checkpoint_sha256=sha(args.checkpoint),frozen_locomotion_sha256=sha(LOW_EXPORTED),
        initial_actor_observation_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
        initial_actor_sha_representation='C-order float32 little endian; 2 robots x 52 channels',
        policy_history='four prior online PPO iterations from author checkpoint; weights frozen during this evaluation')
    atomic_json(destination/'result.json',result)


def worker(conn,args):
    import contextlib
    torch.set_num_threads(1)
    target=args.output/f'{args.training}--{args.backend}'
    with (target/f'worker-{os.getpid()}.log').open('w',buffering=1) as log, contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        backend=None
        try:
            if args.backend=='cpu':
                backend=Backend('cpu');policy=backend.prepare(load_policy(args.checkpoint));low=backend.prepare(load_locomotion())
                actor=lambda x:backend.predict(policy.actor,torch.from_numpy(x)).numpy()
                lower=lambda x:backend.predict(low,torch.from_numpy(x)).numpy()
                stats=backend.statistics;devices={name:str(p.device) for name,p in policy.actor.named_parameters()}
            else:
                def request(kind,x):
                    conn.send((kind,x))
                    return conn.recv()
                actor=lambda x:request('actor',x)
                lower=lambda x:request('lower',x)
                stats=lambda:{'backend':'tt-xla','inference_batch_capacity':2*args.workers,
                    'xla_cpu_fallback_counters':{},'fallback_validation':'Checked by shared inference server at every synchronized request.'}
                devices=args.parameter_devices
            while True:
                seed=conn.recv()
                if seed is None:break
                args.seed=seed
                play(args,actor,lower,stats,devices)
                conn.send(('done',seed))
        except BaseException:
            conn.send(('error',traceback.format_exc()))
        finally:
            if backend is not None:backend.close()
            conn.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--training',choices=['cpu','tt-xla'],required=True)
    parser.add_argument('--backend',choices=['cpu','tt-xla'],required=True)
    parser.add_argument('--device-id',type=int,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):raise ValueError('duplicate seeds')
    out=args.output/f'{args.training}--{args.backend}';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    start=time.perf_counter()
    backend=None;procs={};completed=[];context=mp.get_context('spawn')
    try:
        args.parameter_devices={}
        models={}
        if args.backend=='tt-xla':
            backend=Backend('tt-xla',args.device_id)
            policy=backend.prepare(load_policy(args.checkpoint));models={'actor':policy.actor,'lower':backend.prepare(load_locomotion())}
            args.parameter_devices={name:str(p.device) for name,p in policy.actor.named_parameters()}
        seeds=iter(args.seeds)
        for _ in range(min(args.workers,len(args.seeds))):
            parent,child=context.Pipe()
            proc=context.Process(target=worker,args=(child,args))
            proc.start();child.close();procs[parent]=proc;parent.send(next(seeds))
        active=dict(procs)
        while active:
            ready=wait(list(active),timeout=2)
            if not ready:
                dead=[p for p in active.values() if not p.is_alive()]
                if dead:raise RuntimeError('worker death '+str([(p.pid,p.exitcode) for p in dead]))
                continue
            others=[c for c in active if c not in ready]
            if others:ready+=wait(others,timeout=.002)
            calls={'actor':[],'lower':[]}
            for client in ready:
                kind,value=client.recv()
                if kind=='error':raise RuntimeError(value)
                if kind=='done':
                    completed.append(value)
                    seed=next(seeds,None)
                    client.send(seed)
                    if seed is None:del active[client]
                    continue
                calls[kind].append((client,value))
            for kind,requests in calls.items():
                if not requests:continue
                # Forward operations are independent by row. Reserve constant batch shape for XLA.
                count=2*args.workers
                padded=np.zeros((count,requests[0][1].shape[1]),dtype=np.float32)
                for i,(_,value) in enumerate(requests):
                    assert len(value)==2
                    padded[2*i:2*i+2]=value
                outputs=backend.predict(models[kind],torch.from_numpy(padded)).numpy()
                if any(backend.statistics()['xla_cpu_fallback_counters'].values()):raise RuntimeError('XLA CPU fallback')
                for i,(client,_) in enumerate(requests):client.send(outputs[2*i:2*i+2].copy())
        stats=backend.statistics() if backend else {'backend':'cpu'}
        node=Path(f'/sys/class/tenstorrent/tenstorrent!{args.device_id}').resolve().parent.parent
        atomic_json(out/'batch.json',dict(seeds=sorted(completed),count=len(completed),training=args.training,inference=args.backend,
            workers=args.workers,checkpoint_sha256=sha(args.checkpoint),scene_sha256=sha(SCENE),backend_stats=stats,
            hardware={'physical_pcie_id':args.device_id,'bdf':node.name,'link_width':int((node/'current_link_width').read_text())} if backend else None,
            forward_batch_rows=2*args.workers if backend else 2,simulation='CPU ovphysx 0.6.3; independent instance per episode',
            wall_s=time.perf_counter()-start,all_finished=True))
    finally:
        for p in procs.values():
            p.join(timeout=1)
            if p.is_alive():p.terminate();p.join(timeout=2)
        for c in procs:c.close()
        if backend:backend.close()


if __name__=='__main__':
    main()
