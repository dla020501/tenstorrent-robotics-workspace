"""A fixed common CPU evaluator isolates the effect of the archived two SGD updates."""
from pathlib import Path
import hashlib,time,os
archive=Path('/data/s2/minseok/fp32-nov29/policies-b')
src=Path(__file__).with_name('smol_full_expert.py');body=src.read_text().split('def flat(')[0]
exec(compile(body,str(src),'exec'))
torch.set_num_threads(4);backend.enabled=False
pairs=[(8,24,'train'),(9,48,'train'),(46,32,'prior_validation')]+[(d,t,'new_holdout') for d in (12,20,31,37,44) for t in (24,48)]
def get_frame(d,t):
 o=d['obs'];ix=np.arange(t+1,t+1+model.config.chunk_size)
 raw=dict(image=torch.tensor(o['agentview_rgb'][t][::-1].copy())[None],image2=torch.tensor(o['eye_in_hand_rgb'][t][::-1].copy())[None],state=torch.tensor(np.r_[o['ee_states'][t],o['gripper_states'][t]],dtype=torch.float32)[None],action=torch.tensor(d['actions'][:][np.minimum(ix,len(d['actions'])-1)],dtype=torch.float32)[None],action_is_pad=torch.tensor(ix>=len(d['actions']))[None],task=[h5.stem.removesuffix('_demo').replace('_',' ')])
 return proc(raw)
with h5py.File(h5) as f:data=[get_frame(f[f'data/demo_{d}'],t) for d,t,g in pairs]
records=[dict(demo=d,t=t,split=g,loss={}) for d,t,g in pairs]
report=dict(model='smolvla',hdf5=h5.name,scope='step-1000 original; saved full action expert CPU or NPU-assisted two-update checkpoint, original flow loss. Common CPU evaluator; 117 trained linear projections previously ran on NPU. New holdouts were excluded from those two updates.',trained_parameters=sum(p.numel() for p in pars),records=records)
for arm in ('base','cpu','tt'):
 if arm=='base':restore(initial)
 else:
  ck=torch.load(archive/'generated'/f'smol_full_expert_{arm}.pt',weights_only=True,mmap=True)
  with torch.no_grad():
   for n,p in model.named_parameters():
    if p.requires_grad:p.copy_(ck[n])
 model.train()
 for j,batch in enumerate(data):
  torch.manual_seed(80+j)
  with torch.no_grad():
   val=float(model(dict(batch),noise=noise(30+j),time=torch.tensor([.2+(j%4)*.17]))[0])
  assert np.isfinite(val);records[j]['loss'][arm]=val
 (root/'results/smol-gain.json').write_text(json.dumps(report,indent=2));print(arm,[r['loss'][arm] for r in records],flush=True)
backend.close()
