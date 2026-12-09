"""Greedily decode seven OpenVLA tokens on the original held-out LIBERO observation."""
import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path
import h5py
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer
from safetensors import safe_open

parser=argparse.ArgumentParser()
parser.add_argument('--dtype',choices=['fp32','bf16'],default='fp32')
args=parser.parse_args()
root=Path(__file__).resolve().parent
repo=Path('/data/s2/minseok/vla7')
base=repo/'downloads/openvla-7b-finetuned-libero-spatial'
sys.path.insert(0,str(repo/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor
torch.set_num_threads(9)
torch.set_float32_matmul_precision('highest')
dtype=torch.float32 if args.dtype=='fp32' else torch.bfloat16
def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def decode_fp32(tokens, m):
    centers=torch.as_tensor(m.bin_centers,dtype=torch.float32)
    stats=m.get_action_stats('libero_spatial')
    indices=(m.vocab_size-torch.tensor(tokens)-1).clamp(0,len(centers)-1)
    norm=centers[indices]
    hi,lo=(torch.tensor(stats[k],dtype=torch.float32) for k in ('q99','q01'))
    a=torch.where(torch.tensor(stats['mask'],dtype=torch.bool), (0.5*(norm+1.0))*(hi-lo)+lo,norm)
    a[-1]=-(2.0*a[-1]-1.0).sign()
    assert a.dtype==torch.float32
    return a
sources=collections.Counter()
for path in sorted(base.glob('model-*.safetensors')):
    with safe_open(path,framework='pt',device='cpu') as f:
        for key in f.keys():sources[f.get_slice(key).get_dtype()]+=1
m=OpenVLAForActionPrediction.from_pretrained(base,config=OpenVLAConfig.from_pretrained(base),
         torch_dtype=dtype,attn_implementation='eager',low_cpu_mem_usage=True,local_files_only=True).requires_grad_(False).eval()
p=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
with h5py.File(p) as f:img=f['data/demo_11/obs/agentview_rgb'][32][::-1,::-1].copy()
task=p.stem.removesuffix('_demo').replace('_',' ')
tk=AutoTokenizer.from_pretrained(base,local_files_only=True)
pp=PrismaticImageProcessor.from_pretrained(base,local_files_only=True)
im=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
ids=tk('In: What action should the robot take to '+task.lower()+'?\nOut:',return_tensors='pt').input_ids
if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
pix=pp(im,return_tensors='pt')['pixel_values'].to(dtype)
head=m.language_model.lm_head
hiddens=[]
logits=[]
def capture(module,inputs,output):
    hiddens.append(inputs[0][:,-1,:].detach().clone())
    logits.append(output[:,-1,:].detach().clone())
hook=head.register_forward_hook(capture)
begin=time.perf_counter()
with torch.inference_mode():
    tokens=m.generate(input_ids=ids,pixel_values=pix,max_new_tokens=7,do_sample=False)[0,-7:].tolist()
seconds=time.perf_counter()-begin
hook.remove()
assert len(hiddens)==7 and all(h.dtype==dtype for h in hiddens)
params=collections.Counter()
for param in m.parameters():params[str(param.dtype)]+=param.numel()
buffers=collections.Counter(str(b.dtype) for b in m.buffers() if b.is_floating_point())
report=dict(checkpoint=str(base),source_checkpoint_tensor_dtypes=dict(sources),parameter_elements_by_loaded_dtype=dict(params),
    floating_buffer_count_by_dtype=dict(buffers),torch_version=torch.__version__,threads=torch.get_num_threads(),
    dtype=str(dtype),image_path=str(p),image_key='data/demo_11/obs/agentview_rgb',image_index=32,task=task,
    image_sha256=hashlib.sha256(img.tobytes()).hexdigest(),ids_sha256=digest(ids),pixels_sha256=digest(pix),
    bf16_rounded_pixels_sha256=digest(pix.bfloat16()),tokens=tokens,action_fp32=decode_fp32(tokens,m).tolist(),seconds=seconds,
    hidden_sha256=digest(torch.cat(hiddens)),head_weight_sha256=digest(head.weight[31744:32000].detach()),
    head_range=[31744,32000],parameter_bytes=sum(p.numel()*p.element_size() for p in m.parameters()))
if args.dtype=='fp32':
    torch.save(dict(hidden=torch.cat(hiddens),action_rows=head.weight[31744:32000].detach().clone(),
        reference_full_logits=torch.cat(logits),reference_logits=torch.cat(logits)[:,31744:32000].contiguous(), full_token_ids=tokens,
        config=dict(vocab_size=m.vocab_size,bin_centers=m.bin_centers.tolist(),statistics=m.get_action_stats('libero_spatial')),
        patch_weight=next(v for k,v in m.named_parameters() if k=='vision_backbone.featurizer.patch_embed.proj.weight').detach().clone(),
        patch_bias=next(v for k,v in m.named_parameters() if k=='vision_backbone.featurizer.patch_embed.proj.bias').detach().clone(),
        pixels=pix[:,0:3].contiguous()),root/'head_inputs.pt')
(root/('cpu_'+args.dtype+'.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
