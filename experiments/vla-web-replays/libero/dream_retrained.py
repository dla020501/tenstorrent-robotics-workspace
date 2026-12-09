import sys,os,json,h5py,torch,types,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from collections import deque
from tt_smolvla.tt_backend import TTBackend,TTLinear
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
be=TTBackend(device_ids=[0]) if sys.argv[2]=='tt' else types.SimpleNamespace(enabled=False,close=lambda:None,counts={})
head=TTLinear(m.action_model.net.final_layer.linear,be)
m.action_model.net.final_layer.linear=head
head.requires_grad_(True)
initial={k:v.clone() for k,v in head.state_dict().items()}

import ast,functools
from sim_eval_dream import evaluate
source=root/'src/DreamVLA'
scope=dict(torch=torch,np=np,functools=functools,Image=Image,deque=deque,R=Rotation)
for fn,names in [('utils/data_utils.py',['preprocess_text_calvin','preprocess_image']),('utils/eval_utils_libero.py',['quaternion_to_euler','ModelWrapper'])]:
    text=(source/fn).read_text().replace("'cuda'","'cpu'").replace('"cuda"','"cpu"')
    tree=ast.parse(text)
    exec(compile(ast.Module([x for x in tree.body if getattr(x,'name',None) in names],[]),str(source/fn),'exec'),scope)
class Wrapper(torch.nn.Module):
    def __init__(self,net): super().__init__();self.module=net
    def forward(self,*args,**kw):return self.module(*args,**kw)
wrapper=scope['ModelWrapper'](Wrapper(m),clip,m.image_processor,torch.float32,history_len=7,use_ensembling=True,ensembling_temp=.01,libero_eval_max_steps=600,action_pred_steps=3,gripper_width=True)
tr,mode=sys.argv[1:3];head.load_state_dict(torch.load(root/'generated'/('dream_'+tr+'.pt'),weights_only=True));be.enabled=mode=='tt';wrapper.reset();torch.manual_seed(66);step=0
def action(task,front,hand,state):
    global step
    raw={'agentview_image':front[::-1,::-1].copy(),'robot0_eye_in_hand_image':hand[::-1,::-1].copy(),'robot0_eef_pos':state[:3], 'robot0_eef_quat':Rotation.from_rotvec(state[3:6]).as_quat(),'robot0_gripper_qpos':state[6:]}
    a=wrapper.step(raw,task,step);step+=1
    return a[None]
row=evaluate(action,'libero_object')
out=Path('/data/s2/minseok/vla-web-replays/libero/results')/('dream_retrained_'+tr+'_'+mode+'.json')
out.write_text(json.dumps(dict(train=tr,eval=mode,recipe='two real SGD updates on final DiT projection, original ModelWrapper per-step ensemble, original 128px, five zero settling steps, limit600, seed66. Head device only.',counts=dict(be.counts),**row),indent=2))
print(row);be.close()
