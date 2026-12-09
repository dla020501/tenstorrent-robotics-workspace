import os
import collections
import sys,types,json,torch,numpy as np,h5py
from pathlib import Path
from PIL import Image
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer
from vector_backend import TTLinear,TTBackend
from sim_eval import evaluate
root=Path(__file__).parent.resolve();source=root/'src/VLA-Adapter'
for n in ['prismatic','prismatic.training','prismatic.models','prismatic.vla','prismatic.extern','prismatic.extern.hf']:
    m=types.ModuleType(n);m.__path__=[str(source/n.replace('.','/'))];sys.modules[n]=m
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
torch.set_num_threads(3);torch.set_float32_matmul_precision('highest')

base=root/'downloads/VLA-Adapter-Object'
cfg=OpenVLAConfig.from_pretrained(base)
net=OpenVLAForActionPrediction.from_pretrained(base,config=cfg,torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval().requires_grad_(False)
net.vision_backbone.set_num_images_in_input(2)
stats=json.loads((base/'dataset_statistics.json').read_text());key=next(iter(stats));net.norm_stats=stats
head=L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7,use_pro_version=True)
prop=ProprioProjector(llm_dim=896,proprio_dim=8)
for module,filename in [(head,'action_head--checkpoint.pt'),(prop,'proprio_projector--checkpoint.pt')]:
    state=torch.load(base/filename,map_location='cpu',weights_only=True)
    module.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    module.float().eval().requires_grad_(False)
tok=AutoTokenizer.from_pretrained(base);image_proc=PrismaticImageProcessor.from_pretrained(base);be=TTBackend(device_ids=[0])
class Dense(TTLinear):
    def forward(self,x):return super().forward(x.float()).to(x.dtype)
head.model.fc2=Dense(head.model.fc2.float(),be).requires_grad_(True)
cached=[]
real_predict=head.predict_action
def capture(actions_hidden_states,proprio=None,proprio_projector=None,phase="Inference"):
    if collecting:cached.append((actions_hidden_states.detach().clone(),proprio.detach().clone()))
    return real_predict(actions_hidden_states,proprio=proprio,proprio_projector=proprio_projector,phase=phase)
head.predict_action=capture
collecting=False
def norm(x,stat):
    x=np.asarray(x,dtype=np.float32)
    lo=np.array(stat['q01'],dtype=np.float32);hi=np.array(stat['q99'],dtype=np.float32);mask=stat.get('mask',np.ones_like(lo,dtype=bool))
    return np.clip(np.where(mask,2*(x-lo)/(hi-lo+1e-8)-1,x),-1,1)
def action(task,im,wrist,st):
    processed=[]
    for img in (im,wrist):
        p=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS)
        p=p.crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
        processed.append(image_proc(p,return_tensors='pt')['pixel_values'])
    prompt='<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to '+task.lower()+'?<|im_end|>\n<|im_start|>assistant\n'
    args=tok(prompt,return_tensors='pt');pixels=torch.cat(processed,1).float()
    with torch.no_grad(): a,_=net.predict_action(**args,pixel_values=pixels,proprio=norm(st,stats[key]['proprio']),proprio_projector=prop,action_head=head,unnorm_key=key,do_sample=False)
    assert a.dtype==np.float32,a.dtype
    a[:,6]=-np.sign(2*a[:,6]-1);return a
p=next(Path('/data/libero/libero_object').glob('*alphabet*'))
task=p.stem.removesuffix('_demo').replace('_',' ')

be.enabled=False
