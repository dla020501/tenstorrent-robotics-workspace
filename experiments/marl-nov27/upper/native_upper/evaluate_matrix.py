"""Evaluate the same initial PhysX slots for both freshly trained sets of weights."""
from concurrent.futures import Future,ThreadPoolExecutor
from queue import Queue,Empty
from types import SimpleNamespace
import argparse
import torch
from eval_native import ROOT,UPPER,load_checkpoint,run
from upper_rollout import act


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('backend',choices=['cpu','tt'])
    backend=parser.parse_args().backend
    torch.set_num_threads(1)
    configs=[(w,seed) for w in ['resident_cpu_primitive','resident_xla_primitive'] for seed in [2026,4027]]
    if backend=='tt':
        configs.append(('updated_cpu',2026))
    configs.append(('old_hybrid',2026))
    models={}
    actors={}
    queue=Queue()
    dev=None
    if backend=='tt':
        import ttnn
        from upper_tt import ActorTT
        dev=ttnn.open_device(device_id=0)
    try:
        for w in sorted({w for w,s in configs}):
            m=load_checkpoint(UPPER)
            m.models['policy'].load_state_dict(torch.load(ROOT/f'{w}.pt',weights_only=True)['policy'])
            models[w]=m
            if dev:actors[w]=ActorTT(m.models['policy'],dev)

        def worker(cfg):
            w,seed=cfg
            label=f'seed{seed}_{backend}_{w}'
            args=SimpleNamespace(mode='eval',backend=backend,seed=seed,n=4,steps=8002,weights=w,test_label=label)
            def predict(x):
                if backend=='cpu':return act(models[w],x)
                f=Future()
                queue.put((w,x,f))
                return f.result()
            return run(args,models[w],predict)

        with ThreadPoolExecutor(max_workers=len(configs)) as pool:
            jobs=[pool.submit(worker,c) for c in configs]
            if dev:
                while not all(f.done() for f in jobs):
                    try:w,x,f=queue.get(timeout=.1)
                    except Empty:continue
                    try:f.set_result(actors[w].forward(x))
                    except Exception as err:f.set_exception(err)
            for f in jobs:f.result()
    finally:
        if dev is not None:ttnn.close_device(dev)


if __name__=='__main__':main()
