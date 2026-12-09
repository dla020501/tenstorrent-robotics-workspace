import torch,h5py,json,numpy as np,ast,types,sys
from torch import nn
from PIL import Image
from pathlib import Path
from typing import Optional,List,Union,Tuple,Type,Sequence,Dict
import timm
from transformers import Qwen2ForCausalLM,Qwen2Model,Qwen2TokenizerFast,LlamaTokenizerFast
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer,Qwen2Config
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import Cache,DynamicCache
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask,_prepare_4d_causal_attention_mask_for_sdpa
from common import *
root=OLD;source=root/'src/EdgeVLA/prismatic'
torch.set_num_threads(4);torch.manual_seed(66)
for path,names in [('models/backbones/llm/multi_qwen.py',['MultitokenQwen2Model','MultitokenQwen2ForCausalLM']),('util/nn_utils.py',['MLPProjector']),('models/backbones/llm/prompting/base_prompter.py',['PromptBuilder']),('models/backbones/llm/prompting/qwen_prompter.py',['QwenPromptBuilder'])]:
    r=source/path
    from abc import ABC,abstractmethod
    tree=ast.parse(r.read_text())
    exec(compile(ast.Module([x for x in tree.body if getattr(x,'name',None) in names],[]),str(r),'exec'),globals())
base=root/'downloads/Qwen2-0.5B'
q=MultitokenQwen2ForCausalLM.from_pretrained(base,torch_dtype=torch.float32,low_cpu_mem_usage=True).eval().requires_grad_(False)
tok=Qwen2TokenizerFast.from_pretrained(base)
r=source/'models/vlas/openvla.py'
fn=next(x for x in ast.walk(ast.parse(r.read_text())) if isinstance(x,ast.FunctionDef) and x.name=='predict_action')
exec(compile(ast.Module([fn],[]),str(r),'exec'),globals())
shim=types.SimpleNamespace(get_prompt_builder=lambda:QwenPromptBuilder('qwen'),vision_backbone=types.SimpleNamespace(image_transform=None),llm_backbone=types.SimpleNamespace(tokenizer=tok),device='cpu')
try:
    predict_action(shim,None,'lift the cube');raise AssertionError('unexpected tokenizer branch')
except ValueError as e:stock_error=str(e)
v=[];trans=[]
for tag,name in [('dino','vit_large_patch14_reg4_dinov2.lvd142m'),('siglip','vit_so400m_patch14_siglip_224')]:
    model=timm.create_model(name,num_classes=0,img_size=224,pretrained=True,pretrained_cfg_overlay={'file':str(root/'downloads'/('merge_'+tag+'.safetensors')),'hf_hub_id':None}).eval().requires_grad_(False)
    v.append(model)
    config=timm.data.resolve_model_data_config(model);config['input_size']=(3,224,224);config['crop_pct']=1.
    trans.append(timm.data.create_transform(**config,is_training=False))
projector=MLPProjector(2176,q.config.hidden_size).eval()
be=TTBackend(device_ids=[0])
head=TTLinear(projector.projector[2],be);projector.projector[2]=head
init={k:v.clone() for k,v in head.state_dict().items()}
path=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
rows=[]
with h5py.File(path) as f:
    for idx,t in [(8,24),(9,48),(46,32)]+[(ep,32) for ep in (0,1,2,3,4,5,6,7,10,11,12,13)]:
        d=f[f'data/demo_{idx}'];im=Image.fromarray(d['obs/agentview_rgb'][t][::-1,::-1]).resize((224,224))
        acts=torch.tensor(d['actions'][t+1],dtype=torch.float32)
        with torch.no_grad():
            features=torch.cat([m.get_intermediate_layers(tr(im)[None],n={len(m.blocks)-2})[0] for m,tr in zip(v,trans)],dim=-1)
        prompt=QwenPromptBuilder('qwen');prompt.add_turn('human','What action should the robot take to '+path.stem.removesuffix('_demo').replace('_',' ')+'?')
        ids=tok(prompt.get_prompt(),return_tensors='pt').input_ids
        target=(tok.vocab_size-torch.from_numpy(np.digitize(np.clip(acts.numpy(),-1,1),np.linspace(-1,1,256,dtype=np.float32)))).long()
        rows.append((features,ids,target))
del v
def forward(i,labels=True):
    x,ids,target=rows[i];proj=projector(x).float()
    tail=target[None] if labels else torch.full((1,7),tok.eos_token_id)
    full=torch.cat([ids,tail,torch.tensor([[tok.eos_token_id]])],dim=1)
    emb=q.model.embed_tokens(full)
    emb=torch.cat((emb[:,:1],proj,emb[:,1:]),1)
    hidden=q.model(inputs_embeds=emb,attention_mask=torch.ones(emb.shape[:2],dtype=torch.long),use_cache=False).last_hidden_state[:,-9:-2]
    logits=q.lm_head(hidden).float()
    return torch.nn.functional.cross_entropy(logits[0],target) if labels else logits[0]

r={};previous={};grads={};trained={}
initial=snap(head)
for mode in ('cpu','tt'):
    be.enabled=mode=='tt';head.load_state_dict(initial)
    with torch.no_grad():
        b=[fp(forward(i)).item() for i in range(3)]
        previous[mode]=fp(forward(2,False))[:,tok.vocab_size-256:tok.vocab_size].clone()
    for i in range(2):
        head.zero_grad();fp(forward(i)).backward();g=gradient(head)
        if i==0:grads[mode]=g
        update(head,be,mode,.0001,g)
    with torch.no_grad():a=[fp(forward(i)).item() for i in range(3)]
    trained[mode]=snap(head);torch.save(trained[mode],ROOT/'weights'/('edge-'+mode+'.pt'))
    r[mode]=dict(before=b,after=a,changed=metric(flatten(initial),flatten(trained[mode])))
    print(mode,r[mode],flush=True)
heldout={}
for label,checkpoint in [('initial',initial),('cpu',trained['cpu']),('tt',trained['tt'])]:
    head.load_state_dict(checkpoint);be.enabled=False;heldout[label]=[]
    with torch.no_grad():
        for i,ep in enumerate((0,1,2,3,4,5,6,7,10,11,12,13),3):
            logits=forward(i,False)[:,tok.vocab_size-256:tok.vocab_size]
            truth=rows[i][2]-(tok.vocab_size-256)
            prediction=logits.argmax(-1); correct=int((prediction==truth).sum())
            heldout[label].append(dict(demo=ep,frame=32,teacher_forced_ce=forward(i).item(),
                decoded_token_matches=correct,mean_absolute_bin_error=(prediction-truth).abs().float().mean().item()))
save('edge-independent',dict(heldout=heldout,initial_sha256=digest(initial),
     steps=2,learning_rate=.0001,train_demos=[8,9],changed=r,device_calls=dict(be.counts)))
cross={}
for t in ('cpu','tt'):
    head.load_state_dict(trained[t]);be.enabled=False
    with torch.no_grad():a=forward(2,False)[:,tok.vocab_size-256:tok.vocab_size];be.enabled=True;b=forward(2,False)[:,tok.vocab_size-256:tok.vocab_size]
    cross[t]=dict(error=metric(a,b),matches=(a.argmax(-1)==b.argmax(-1)).sum().item())
be.close()
save('edge',dict(scope="kScale Qwen EdgeVLA source classes and full forward configuration with upstream DINOv2+SigLIP, generic Qwen2-0.5B and newly seeded projector. Author S3 checkpoint unavailable. Two actual labeled LIBERO demo updates to final MLPProjector linear.",stock_predict_action_error=stock_error,initial_sha256=digest(initial),trainable=sum(p.numel() for p in head.parameters()),training=r,initial_logits=metric(previous['cpu'],previous['tt']),trained_logits_same_weights=cross,initial_argmax_matches=(previous['cpu'].argmax(-1)==previous['tt'].argmax(-1)).sum().item(),first_gradient=metric(flatten(grads['cpu']),flatten(grads['tt'])),updated_parameters=metric(flatten(trained['cpu']),flatten(trained['tt'])),hardware=dict(be.counts)))
