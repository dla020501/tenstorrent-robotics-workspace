"""Hold inputs and checkpoints fixed on the two inference runtimes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from decplm_mujoco.backend import Backend
from decplm_mujoco.paths import HIGH_CHECKPOINT
from decplm_mujoco.policy import load_locomotion, load_policy


def metrics(left, right):
    assert left.dtype == right.dtype == np.float32
    delta=np.subtract(left,right,dtype=np.float32)
    return dict(values=delta.size, max_abs=float(abs(delta).max()), rmse=float(np.sqrt(np.mean(np.square(delta,dtype=np.float32), dtype=np.float32))),
                mae=float(np.mean(abs(delta),dtype=np.float32)), reference_abs_max=float(abs(left).max()))


def predict(model, backend, rows):
    outputs=[]
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        padded=np.zeros((32,rows.shape[1]),np.float32)
        padded[:len(batch)]=batch
        outputs.append(backend.predict(model,torch.from_numpy(padded)).numpy()[:len(batch)])
    return np.concatenate(outputs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--device-id',type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    samples=sorted((args.directory/'rollouts'/'author--cpu').glob('*/policy_io.npz'))
    inputs={}
    for name in ['actor','lower']:
        arrays=[]
        for file in samples:
            with np.load(file) as loaded:
                data=loaded[name+'_inputs']
                arrays.append(data.reshape(-1,data.shape[-1]))
        inputs[name]=np.ascontiguousarray(np.concatenate(arrays),np.float32)
    checkpoints={'author':HIGH_CHECKPOINT, 'cpu':args.directory/'online-cpu/checkpoint.pt',
                    'tt-xla':args.directory/'online-tt-xla/checkpoint.pt'}
    cpu=Backend('cpu'); npu=Backend('tt-xla',args.device_id)
    try:
        compare={}
        models_on_cpu={}
        for arm,checkpoint in checkpoints.items():
            original=load_policy(checkpoint)
            candidate=npu.prepare(load_policy(checkpoint))
            left=predict(original.actor,cpu,inputs['actor']);right=predict(candidate.actor,npu,inputs['actor'])
            models_on_cpu[arm]=left
            compare[arm]=metrics(left,right)
        lower=load_locomotion()
        compare['frozen_lower']=metrics(predict(lower,cpu,inputs['lower']),predict(npu.prepare(load_locomotion()),npu,inputs['lower']))
        trained=metrics(models_on_cpu['cpu'],models_on_cpu['tt-xla'])
        state_a=load_policy(checkpoints['cpu']).state_dict(); state_b=load_policy(checkpoints['tt-xla']).state_dict()
        weights=metrics(np.concatenate([v.numpy().flatten() for v in state_a.values()]),
                        np.concatenate([state_b[k].numpy().flatten() for k in state_a]))
        result=dict(data='All upper/lower observations from three 14 s closed-loop author-to-CPU PhysX episodes, exactly replayed on each device. Batch size 32 with identical zero padding.', 
            seeds=[int(p.parent.name) for p in samples],
            inputs={name:{'shape':v.shape,'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for name,v in inputs.items()},
            checkpoint_sha256={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in checkpoints.items()},
            same_weights_cpu_vs_npu_actions=compare, independent_online_training_cpu_vs_npu_weights=weights,
            distinct_trained_states_on_same_cpu_actions=trained, backend=npu.statistics(),all_finished=True)
        assert not any(result['backend']['xla_cpu_fallback_counters'].values())
        (args.directory/'replay.json').write_text(json.dumps(result,indent=2))
    finally:
        npu.close()


if __name__=='__main__':
    main()
