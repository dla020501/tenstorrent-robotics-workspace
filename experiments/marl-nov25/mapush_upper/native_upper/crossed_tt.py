"""Evaluate both trained checkpoints on one TT device while two separate native PhysX simulations progress."""
from concurrent.futures import Future,ThreadPoolExecutor
from queue import Queue,Empty
from types import SimpleNamespace
import torch
import ttnn
from eval_native import ROOT,UPPER,load_checkpoint,run
from upper_tt import ActorTT


def main():
    torch.set_num_threads(1)
    queue=Queue()
    device=ttnn.open_device(device_id=0)
    try:
        models={}
        actors={}
        for weight in ['updated_cpu','updated_tt','released']:
            model=load_checkpoint(UPPER)
            if weight!='released':
                model.models['policy'].load_state_dict(torch.load(ROOT/f'{weight}.pt',weights_only=True)['policy'])
            models[weight]=model
            actors[weight]=ActorTT(model.models['policy'],device)

        def work(weight):
            args=SimpleNamespace(mode='eval',backend='tt',seed=2026,n=4,steps=8002,weights=weight)
            if weight=='released': args.test_label='repeat_tt_released'
            def predict(x):
                result=Future()
                queue.put((weight,x,result))
                return result.result()
            return run(args,models[weight],predict)

        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(work,w) for w in models]
            while not all(job.done() for job in jobs):
                try: weight,x,response=queue.get(timeout=.1)
                except Empty:continue
                try:response.set_result(actors[weight].forward(x))
                except Exception as err:response.set_exception(err)
            for job in jobs:job.result()
    finally:
        ttnn.close_device(device)


if __name__=='__main__': main()
