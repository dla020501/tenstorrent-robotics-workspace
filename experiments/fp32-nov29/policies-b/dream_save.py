import sys,os,json,h5py,torch,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from collections import deque
from vector_backend import TTBackend,TTLinear
from sim_eval import evaluate
root=Path(__file__).parent.resolve();sys.path[:0]=[str(root/'src/DreamVLA'),str(root/'src/clip')]
os.chdir(root/'dreamrun')
import clip
from models.dreamvla_model import DreamVLA
torch.set_num_threads(5);torch.manual_seed(66)
m=DreamVLA(finetune_type='libero_object',clip_device='cpu',vit_checkpoint_path=str(root/'downloads/dream-frozen/mae_pretrain_vit_base.pth'),sequence_length=7,num_resampler_query=16,num_obs_token_per_image=9,action_pred_steps=3,obs_pred=True,transformer_layers=24,hidden_dim=1024,transformer_heads=16,phase='evaluate',gripper_width=True,use_dit_head=True,sam_feat_pred=True,attn_implementation='sdpa')
sd=torch.load(root/'downloads/DreamVLA/libero_obj_94.pth',weights_only=True,mmap=True,map_location='cpu')['model_state_dict']
r=m.load_state_dict({k.removeprefix('module.'):v for k,v in sd.items()},strict=False)
print('loaded',len(sd),'missing prefixes',sorted(set(k.split('.')[0] for k in r.missing_keys)),'unexpected',r.unexpected_keys,flush=True)
m.eval().requires_grad_(False);m.vision_encoder.bfloat16();m._init_model_type()
be=TTBackend(device_ids=[0])
head=TTLinear(m.action_model.net.final_layer.linear,be)
m.action_model.net.final_layer.linear=head
head.requires_grad_(True)
initial={k:v.clone() for k,v in head.state_dict().items()}
history=deque(maxlen=7);step=0
def estimate(task,im,wrist,st):
    global step
    front=m.image_processor(Image.fromarray(np.ascontiguousarray(im[:,::-1])));hand=m.image_processor(Image.fromarray(np.ascontiguousarray(wrist[::-1,::-1])))
    state=torch.tensor(np.r_[st[:3],Rotation.from_rotvec(st[3:6]).as_euler('xyz'),st[6:]],dtype=torch.float32)
    history.append((front,hand,state));k=len(history)-1
    h=list(history)+[history[-1]]*(7-len(history))
    primary,wrist,states=[torch.stack(a)[None] for a in zip(*h)]
    text=clip.tokenize([task],truncate=True)[:,None].repeat(1,7,1)
    torch.manual_seed(6600+step);step+=1
    with torch.no_grad():
        outputs=m(primary,wrist,states,text,action=torch.zeros(1,7,7),mode='test')
    a=torch.cat(outputs[:2],-1)[0,k].cpu().numpy().copy()
    a[:,6]=np.where(a[:,6]>.5,1.,-1.)
    return a
conditions=[]
def capture(mod,args,kwargs): conditions.append(kwargs.get('conditions',args[0]).detach().clone())
handle=m.action_model.net.z_embedder.register_forward_pre_hook(capture,with_kwargs=True)
p=next(Path('/data/libero/libero_object').glob('*alphabet*'));task=p.stem.removesuffix('_demo').replace('_',' ')
obs=[];ys=[]
with h5py.File(p) as f:
    for i,t in [(8,24),(9,48),(11,32)]:
        d=f[f'data/demo_{i}'];o=d['obs'];obs.append((task,o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]]));a=d['actions'][t+1:t+4].copy();a[:,6]=(a[:,6]+1)/2;ys.append(torch.tensor(a[None],dtype=torch.float32))
res={'scope':'fixed published frozen encoders, train DiT final projection; 3-step open-loop policy, history at replan instants','loaded_checkpoint_keys':len(sd),'missing_prefixes':sorted(set(k.split('.')[0] for k in r.missing_keys)),'unexpected':r.unexpected_keys,'training':{},'rollouts':[]};out=(root/'results/dream_train_replay.json');states={};before={}
for mode in ['cpu','tt']:
    be.enabled=mode=='tt';head.load_state_dict(initial);z=[]
    for i,o in enumerate(obs):
        history.clear();step=0;conditions.clear()
        a=estimate(*o);z.append(conditions[-1][:1].clone())
        if i==2:before[mode]=a
    def loss(i):
        torch.manual_seed(33+i);return m.action_model.loss(ys[i],z[i])
    with torch.no_grad():v0=[float(loss(i)) for i in range(3)]
    opt=torch.optim.SGD(head.parameters(),lr=.0001)
    for i in range(2):
        opt.zero_grad();loss(i).backward();opt.step()
    with torch.no_grad():vf=[float(loss(i)) for i in range(3)]
    states[mode]={k:v.clone() for k,v in head.state_dict().items()}
    res['training'][mode]={'before':v0,'after':vf};out.write_text(json.dumps(res,indent=2));print(mode,res['training'][mode],flush=True)
res['same_checkpoint_actions']={}
for tr,weights in states.items():
    head.load_state_dict(weights);vals={}
    for mode in ['cpu','tt']:
        history.clear();step=0;conditions.clear();be.enabled=mode=='tt'
        vals[mode]=estimate(*obs[2]).astype('float32')
    err=np.abs(vals['cpu']-vals['tt'])
    res['same_checkpoint_actions'][tr]=dict(mae6=float(err[:,:6].mean(dtype=np.float32)),max6=float(err[:,:6].max()))
handle.remove()
d=before['cpu']-before['tt'];res.update(mae6=float(abs(d[:,:6]).mean()),maxabs6=float(abs(d[:,:6]).max()),counts=dict(be.counts));out.write_text(json.dumps(res,indent=2))

for mode,weights in states.items():torch.save(weights,root/'generated'/('dream_'+mode+'.pt'))
be.close()
