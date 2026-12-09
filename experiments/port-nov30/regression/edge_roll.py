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
be=TTBackend(device_ids=[0]) if sys.argv[2]=='tt' else types.SimpleNamespace(enabled=False,close=lambda:None)
head=TTLinear(projector.projector[2],be);projector.projector[2]=head
tr,ev=sys.argv[1:3]
prior=Path('/data/s2/minseok/fp32-nov29/policies-c')
assert digest(snap(head))==json.loads((prior/'records/edge.json').read_text())['initial_sha256']
if tr!='initial':
    head.load_state_dict(torch.load(prior/'weights'/('edge-'+tr+'.pt'),weights_only=True))
checkpoint_sha=digest(snap(head))
be.enabled=ev=='tt'
import os
os.environ['FP32_VIDEO']=str(ROOT/'videos'/f'edge-{tr}-{ev}.mp4')
os.environ['FP32_TRAJECTORY']=str(ROOT/'videos'/f'edge-{tr}-{ev}.npz')
from sim_eval import evaluate
from numpy import ndarray
def action(task,img,wrist,state):
    im=Image.fromarray(img).resize((224,224))
    prompt=QwenPromptBuilder('qwen');prompt.add_turn('human','What action should the robot take to '+task+'?')
    ids=tok(prompt.get_prompt(),return_tensors='pt').input_ids
    full=torch.cat((ids,torch.full((1,8),tok.eos_token_id)),1)
    with torch.no_grad():
        feat=torch.cat([m.get_intermediate_layers(tf(im)[None],n={len(m.blocks)-2})[0] for m,tf in zip(v,trans)],-1)
        emb=q.model.embed_tokens(full);emb=torch.cat((emb[:,:1],projector(feat).float(),emb[:,1:]),1)
        h=q.model(inputs_embeds=emb,attention_mask=torch.ones(emb.shape[:2],dtype=torch.long),use_cache=False).last_hidden_state[:,-9:-2]
        scores=q.lm_head(h).float()[0,:,tok.vocab_size-256:tok.vocab_size]
        idx=scores.argmax(-1).numpy()
    bins=np.linspace(-1,1,256,dtype=np.float32);centers=(bins[:-1]+bins[1:])*.5
    a=centers[np.clip(255-idx,0,254)].astype('float32')
    return a[None]
res=evaluate(action,'libero_object')
res.update(train=tr,eval=ev,checkpoint_sha256=checkpoint_sha,scope='Exploratory Qwen2 nonautoregressive decoder, uses 7 EOS placeholders, constrains logits to 256 action bins, directly decodes the raw [-1,1] demo actions used for training. Decision returned on every observation. No author-task checkpoint.')
res.update(video=f'videos/edge-{tr}-{ev}.mp4',trajectory=f'videos/edge-{tr}-{ev}.npz')
save('edge-roll-'+tr+'-'+ev,res)
print(res,flush=True)
be.close()
