"""One CPU-only full-policy rollout, replacing the final SGEMM by the XLA worker's FP32 operation order."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

root=Path(__file__).parent.resolve()
standard=json.loads((root/'results/adapter_torch.json').read_text())
arms={(r['train'],r['eval']):r for r in standard['rollouts']}
assert len(arms)==4
cpu_actions=np.load(arms['cpu','cpu']['action_trace'])
device_actions=np.load(arms['cpu','tt']['action_trace'])
source=root/'adapter_torch.py'
prefix=source.read_text().split("for mode in ('cpu','tt'):")[0]
prefix=prefix.replace("out=Path('"+str(root/'results/adapter_torch.json')+"')","out=Path('"+str(root/'adapter-tree-control-stage.json')+"')")
exec(compile(prefix,str(source),'exec'))
assert not be.enabled
restore(initial)
before=action(*samples[2][0])
with torch.no_grad():b=[float(loss(i)) for i in range(3)]
opt=torch.optim.SGD(pars,lr=1e-5)
for i in range(2):
    opt.zero_grad(set_to_none=True);loss(i).backward();opt.step()
with torch.no_grad():a=[float(loss(i)) for i in range(3)]
assert {'before':b,'after':a}==standard['training']['cpu']
weights={k:v.detach().clone() for k,v in head.model.fc2.state_dict().items()}
torch.save(weights,root/'adapter_cpu_train_control_weights.pt')
def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def tree(a,b):
    n=1<<(a.shape[-1]-1).bit_length()
    l=torch.nn.functional.pad(a,(0,n-a.shape[-1]))
    r=torch.nn.functional.pad(b.T,(0,n-b.shape[0])).T
    z=l.unsqueeze(-1)*r.unsqueeze(0)
    while z.shape[1]>1:
        z=z.reshape(z.shape[0],z.shape[1]//2,2,z.shape[2])
        z=z[:,:,0]+z[:,:,1]
    return z[:,0]
def host_mm(left,right,*,transpose_left=False,transpose_right=False,weight=None,phase='forward'):
    a=left.T if transpose_left else left
    b=right.T if transpose_right else right
    assert a.device.type==b.device.type=='cpu' and a.dtype==b.dtype==torch.float32
    val=torch.empty(len(a),b.shape[1],dtype=torch.float32)
    for i in range(0,len(a),64):
        for j in range(0,b.shape[1],64):
            blocks=[]
            for p in range(0,a.shape[1],1024):
                blocks.append(tree(a[i:i+64,p:p+1024].contiguous(),b[p:p+1024,j:j+64].contiguous()))
            while len(blocks)>1:
                blocks=[blocks[k]+blocks[k+1] if k+1<len(blocks) else blocks[k] for k in range(0,len(blocks),2)]
            val[i:i+64,j:j+64]=blocks[0]
    return val
be.mm=host_mm
first={}
def policy(task,im,wrist,st):
    if not first:
        be.enabled=False
        baseline=np.asarray(action(task,im,wrist,st))
        first['regular_cpu_equal_to_recorded_std_cpu_train_cpu_eval_first_chunk']=bool(np.array_equal(baseline,cpu_actions[:len(baseline)]))
        first['regular_cpu_first_chunk_mae_vs_std_cpu']=float(np.abs(baseline-cpu_actions[:len(baseline)]).mean(dtype=np.float32))
    be.enabled=True
    val=np.asarray(action(task,im,wrist,st))
    if 'tree_first_chunk_equal_to_recorded_npu' not in first:
        first['tree_first_chunk_equal_to_recorded_npu']=bool(np.array_equal(val,device_actions[:len(val)]))
        first['tree_first_chunk_vs_npu_mae_six_axes']=float(np.abs(val[:,:6]-device_actions[:len(val),:6]).mean(dtype=np.float32))
    return val
os.environ['REPLAY_SERIES']='adapter_tree_control-cpu-tree'
record=dict(scope='Only final output projection changes from ordinary CPU linear to the XLA worker operation order. Entire policy and simulation run on CPU. CPU-trained weights independently reconstructed with the identical script, inputs, seeds and two updates; original run did not serialize weights.',
            training_metrics_bitwise_same_python_floats=({'before':b,'after':a}==standard['training']['cpu']),
            trained_parameter_sha256={k:digest(t) for k,t in weights.items()},
            chip_handles_before=[str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if '/dev/tenstorrent/' in str(p.resolve())],
            worker_software=str(Path('/data/s2/minseok/fp32-nov29/tasks/worker.py')),
            dims=[8,896,7],padded_inner_dim=1024,bounds=dict(rows=64,cols=64,contraction=1024),seed=7)
z=evaluate(policy,'libero_object')
new=np.load(z['action_trace'])
def compare(tr):
    overlap=min(len(new),len(tr))
    delta=np.abs(np.subtract(new[:overlap],tr[:overlap],dtype=np.float32))
    ix=np.flatnonzero((delta!=0).any(axis=1))
    return dict(overlap=overlap,steps_same=len(new)==len(tr),all_applied_actions_bitwise_equal=np.array_equal(new,tr),
                equal_action_steps=int((delta==0).all(axis=1).sum()),first_unequal_step=(None if not len(ix) else int(ix[0])+1),
                max_abs=delta.max().item(),mae_six_axes=delta[:,:6].mean(dtype=np.float32).item())
record.update(first=first,rollout=z,
              vs_standard_cpu_train_npu_eval=compare(device_actions),vs_standard_cpu_train_cpu_eval=compare(cpu_actions),
              equal_initial_observation=z['initial_observation_sha256']==arms['cpu','cpu']['initial_observation_sha256']==arms['cpu','tt']['initial_observation_sha256'],
              equal_video_sha_to_npu=z['sha256']==arms['cpu','tt']['sha256'],
              chip_handles_after=[str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if '/dev/tenstorrent/' in str(p.resolve())])
assert not record['chip_handles_before'] and not record['chip_handles_after'] and be.proc is None
(root/'adapter_tree_control.json').write_text(json.dumps(record,indent=2))
