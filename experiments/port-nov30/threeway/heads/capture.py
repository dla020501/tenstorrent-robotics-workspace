"""Capture real inputs by observing the original action-head call on a real LIBERO frame."""
import sys,torch,h5py,numpy as np,json,hashlib
from torch import nn
from pathlib import Path
dest=Path(__file__).parent;demo=dest.parents[1]/'demo';sys.path.insert(0,str(demo))
name=sys.argv[1];source=demo/(name+'.py')
code=source.read_text()
prefix=code.split('class Last(nn.Module):' if name=='merge_tall' else 'class Dense(TTLinear):')[0]
action='def norm('+code.split('def norm(',1)[1].split("p=next(Path('/data/libero")[0]
action=action.split('initial={')[0]
ctx={'__file__':str(source)}
exec(compile(prefix+'\n'+action,str(source),'exec'),ctx)
head=ctx['head'];original=head.predict_action;hidden={}
def observe(*args,**kwargs):
 hidden['h']=args[0] if args else kwargs['actions_hidden_states']
 if 'proprio' in kwargs:hidden['pr']=kwargs['proprio']
 return original(*args,**kwargs)
head.predict_action=observe
def collect(module,inputs,output):
 hidden['x']=inputs[0].detach().cpu();hidden['pred']=output.detach().cpu()
head.model.fc2.register_forward_hook(collect);assert type(head.model.fc2) is nn.Linear
file=next(Path('/data/libero/libero_object').glob('*alphabet*'));task=file.stem.removesuffix('_demo').replace('_',' ')
with h5py.File(file) as handle:
 d=handle['data/demo_8'];o=d['obs'];t=24
 state=np.r_[o['ee_states'][t],o['gripper_states'][t]]
 v=ctx['action'](task,o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],state)
 y=d['actions'][t+1:t+9].astype(np.float32);y[:,6]=(1-y[:,6])/2
 hidden['y']=torch.tensor(ctx['norm'](y,ctx['stats'][ctx['key']]['action']),dtype=torch.float32)
hidden={k:torch.as_tensor(v).detach().cpu() for k,v in hidden.items()}
w=head.model.fc2.state_dict();torch.save({**hidden,'weight':w['weight'],'bias':w['bias']},dest/(name+'-features.pt'))
# Transfer the original class' parameters for a native whole-action-head control; all VLM parameters stay on the host.
torch.save({'head':head.state_dict(),'proprio':ctx['prop'].state_dict()},dest/(name+'-head.pt'))
print(name,{k:list(v.shape) for k,v in hidden.items()},flush=True)
