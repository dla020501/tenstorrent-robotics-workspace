import torch,h5py,numpy as np,sys
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer
root=Path('/data/s2/minseok/vla7');sys.path.insert(0,str(root/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor
torch.set_num_threads(8);torch.set_float32_matmul_precision('highest');p=next((root/'downloads').glob('openvla-7b*'))
m=OpenVLAForActionPrediction.from_pretrained(p,config=OpenVLAConfig.from_pretrained(p),torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval()
proc=PrismaticImageProcessor.from_pretrained(p);token=AutoTokenizer.from_pretrained(p);stat=m.get_action_stats('libero_spatial')
lo=np.array(stat['q01'],dtype=np.float32);hi=np.array(stat['q99'],dtype=np.float32);mask=np.array(stat.get('mask',[True]*7))
w=m.language_model.lm_head.weight.detach()[31744:32000].float().clone()
hidden=[];actions=[];rewards=[]
def capture(mod,args):hidden.append(args[0][:,-8:-1].detach().float().clone())
m.language_model.lm_head.register_forward_pre_hook(capture)
fpath=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
task=fpath.stem.removesuffix('_demo').replace('_',' ')
with h5py.File(fpath) as f,torch.no_grad():
    for demo in [8,9,11]:
        d=f[f'data/demo_{demo}']
        for t in [24,len(d['actions'])-2]:
            img=Image.fromarray(d['obs/agentview_rgb'][t][::-1,::-1]).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
            a=np.asarray(d['actions'][t+1],dtype=np.float32).copy();a[6]=(1-a[6])/2
            norm=np.where(mask,2*(a-lo)/(hi-lo+1e-8)-1,a)
            target=torch.from_numpy(32000-np.digitize(np.clip(norm,-1,1),np.asarray(m.bins,dtype=np.float32))).long()[None]
            tokens=token('In: What action should the robot take to '+task+'?\nOut:',return_tensors='pt').input_ids
            if tokens[0,-1]!=29871:tokens=torch.cat([tokens,torch.tensor([[29871]])],1)
            m(input_ids=torch.cat([tokens,target],1),pixel_values=proc(img,return_tensors='pt')['pixel_values'].float(),use_cache=False)
            actions.append(target-31744);rewards.append(float(d['rewards'][t+1]))
result=dict(x=torch.cat(hidden),targets=torch.cat(actions),rewards=rewards,w=w)
target=Path(__file__).parent/'strict/features.pt'
if target.exists():
    previous=torch.load(target,weights_only=True)
    proof={k:torch.equal(v,previous[k]) for k,v in result.items() if isinstance(v,torch.Tensor)}
    (target.parent/'feature_precision.json').write_text(__import__('json').dumps({'all_tensor_bits_equal':proof,'target_dtype':'normalized in float32 then converted to integer action bins','source_demo_dtype':'float64','output_hidden_dtype':str(result['x'].dtype)}))
    if not all(proof.values()):raise ValueError('previous input changed: rerun training and evaluation with new features')
else:torch.save(result,target)
print('recorded LIBERO rewards',rewards,flush=True)
