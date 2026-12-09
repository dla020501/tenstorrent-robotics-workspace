"""Extract teacher-forced FP32 token states from untouched demonstration episodes."""
import hashlib,json,sys
from pathlib import Path
import h5py
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer
root=Path('/data/s2/minseok/vla7')
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor

torch.set_num_threads(8)
torch.set_float32_matmul_precision('highest')
base=root/'downloads/openvla-7b-finetuned-libero-spatial'
m=OpenVLAForActionPrediction.from_pretrained(base,config=OpenVLAConfig.from_pretrained(base),torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval()
proc=PrismaticImageProcessor.from_pretrained(base)
token=AutoTokenizer.from_pretrained(base)
stat=m.get_action_stats('libero_spatial')
lo=np.array(stat['q01'],dtype=np.float32);hi=np.array(stat['q99'],dtype=np.float32);mask=np.array(stat.get('mask',[True]*7))
xs=[];ys=[];groups=[];labels=[]
def capture(mod,args):
    xs.append(args[0][:,-8:-1].detach().float().clone())
m.language_model.lm_head.register_forward_pre_hook(capture)
data=Path('/data/libero/libero_spatial')
trainfile=next(data.glob('*between*ramekin*'))
sets=[('train-replay-control',trainfile,[8]),('same-task',trainfile,[0,1,2,3,4,5]),('other-task',next(data.glob('*from_table_center*')),[0,1,2,3,4,5])]
with torch.inference_mode():
    for group,file,demos in sets:
        task=file.stem.removesuffix('_demo').replace('_',' ')
        with h5py.File(file) as f:
            for demo in demos:
                d=f[f'data/demo_{demo}']
                for t in [24,len(d['actions'])-2]:
                    img=Image.fromarray(d['obs/agentview_rgb'][t][::-1,::-1]).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
                    a=np.asarray(d['actions'][t+1],dtype=np.float32).copy();a[6]=(1-a[6])/2
                    norm=np.where(mask,2*(a-lo)/(hi-lo+1e-8)-1,a)
                    target=torch.from_numpy(32000-np.digitize(np.clip(norm,-1,1),np.asarray(m.bins,dtype=np.float32))).long()[None]
                    ids=token('In: What action should the robot take to '+task+'?\nOut:',return_tensors='pt').input_ids
                    if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],1)
                    m(input_ids=torch.cat([ids,target],1),pixel_values=proc(img,return_tensors='pt')['pixel_values'].float(),use_cache=False)
                    ys.append(target);groups.append(group)
                    labels.append(dict(group=group,file=file.name,demo=demo,frame=t,target_frame=t+1,reward=float(d['rewards'][t+1])))
                torch.save(dict(x=torch.cat(xs),target=torch.cat(ys),records=labels),out/'heldout-features.pt')
                print(group,demo,flush=True)
old=Path('/data/s2/minseok/fp32-nov29/tasks/strict')
prior=torch.load(old/'features.pt',weights_only=True)
rep=torch.cat(xs)[:2]
assert torch.equal(rep,prior['x'][:2]) and torch.equal(torch.cat(ys)[:2],prior['targets'][:2]+31744)
(out/'heldout-split.json').write_text(json.dumps(dict(original_training_demonstrations={'OpenVLA':[8],'RL4VLA':[8,9,11],'VLA-RFT':[8,9,11],'RLinf-VLA':[8,9,11]},control_reproduced_original_train_states_bitwise=True,records=labels),indent=2))
