from pathlib import Path
import json,torch,sys,h5py,numpy as np,hashlib
from PIL import Image
from transformers import AutoTokenizer
from sim_eval import evaluate
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor
base=root/'downloads/openvla-7b-finetuned-libero-spatial'
out=Path('/workspace/workspace/outputs/vla7/openvla_stock_pretrained_cpu.json')
torch.set_num_threads(5)
m=OpenVLAForActionPrediction.from_pretrained(base,config=OpenVLAConfig.from_pretrained(base),torch_dtype=torch.bfloat16,attn_implementation='eager',low_cpu_mem_usage=True).eval()
tk=AutoTokenizer.from_pretrained(base)
pp=PrismaticImageProcessor.from_pretrained(base)
def encode(task,img):
    im=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
    ids=tk('In: What action should the robot take to '+task.lower()+'?\nOut:',return_tensors='pt').input_ids
    if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
    return ids,pp(im,return_tensors='pt')['pixel_values'].bfloat16()
@torch.inference_mode()
def action(task,img,wrist,state):
    ids,pixels=encode(task,img)
    a=m.predict_action(input_ids=ids,pixel_values=pixels,unnorm_key='libero_spatial',do_sample=False)
    a[6]=-np.sign(2*a[6]-1)
    return a[None].astype('float32')
p=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
with h5py.File(p) as f: img=f['data/demo_11/obs/agentview_rgb'][32][::-1,::-1]
task=p.stem.removesuffix('_demo').replace('_',' ')
ids,pixels=encode(task,img)
def sha(t): return hashlib.sha256(t.view(torch.uint8).contiguous().numpy().tobytes()).hexdigest()
with torch.inference_mode():tokens=m.generate(input_ids=ids,pixel_values=pixels,max_new_tokens=7,do_sample=False)[0,-7:].tolist()
r=dict(scope='Original HF policy, unchanged released Spatial weights, eager BF16 CPU. Exact same crop, pixels and text as the full TTNN test.',ids_sha256=sha(ids),pixels_sha256=sha(pixels),heldout_action=action(task,img,None,None).tolist(),heldout_token_ids=tokens)
out.write_text(json.dumps(r,indent=2))
r.update(evaluate(action,'libero_spatial'));out.write_text(json.dumps(r,indent=2))
