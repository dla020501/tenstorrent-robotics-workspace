"""Run the released 7B checkpoint's unchanged OpenVLAForActionPrediction.predict_action on the identical held-out image."""
import sys,os,hashlib,json,traceback,time
from pathlib import Path
import numpy as np,torch,torch_xla
from pcie import check
from torch_xla.debug import metrics
root=Path(__file__).resolve().parent;r7=Path('/data/s2/minseok/vla7');base=r7/'downloads/openvla-7b-finetuned-libero-spatial';mode=sys.argv[1]
threads=5;torch.manual_seed(7);torch.set_num_threads(threads);torch.set_float32_matmul_precision('highest')
prior=Path('/data/s2/minseok/fp32-nov29/openvla')
sys.path[:0]=[str(r7/'py'),str(root/'full-dependencies'),str(r7/'src/openvla/prismatic/extern')]
d=torch.device('cpu') if mode=='cpu' else torch_xla.device();ctx=sys.argv[2] if len(sys.argv)>2 else 'inference_mode';out=root/('whole-openvla-'+mode+('-no-grad' if ctx=='no_grad' else '')+'.json')
j=dict(mode=mode,outer_context=ctx,entry='unmodified OpenVLAForActionPrediction.predict_action(..,do_sample=False)',checkpoint='openvla/openvla-7b-finetuned-libero-spatial',checkpoint_revision='962318cec55ac10993ff0f5f43eda9a270b4c873',source_commit='c8f03f48af692657d3060c19588038c7220e9af9',input='demo_11 ramekin image frame 32, release LIBERO Spatial, fp32 vision + int64 tokens',requested_dtype='float32',cpu_threads=threads,status='running',last_stage='dependencies',device_before=None if mode=='cpu' else check())
def save(stage=None):
 if stage:j['last_stage']=stage
 out.write_text(json.dumps(j,indent=2))
try:
 save('dependencies')
 import transformers,tokenizers,timm,h5py
 from PIL import Image
 from transformers import AutoTokenizer
 from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
 from hf.processing_prismatic import PrismaticImageProcessor
 j['versions']={m.__name__:m.__version__ for m in [torch,transformers,tokenizers,timm]}
 gold=json.loads((prior/'cpu_fp32.json').read_text());tk=AutoTokenizer.from_pretrained(base,local_files_only=True);pp=PrismaticImageProcessor.from_pretrained(base,local_files_only=True)
 with h5py.File(gold['image_path']) as h:img=h[gold['image_key']][gold['image_index']][::-1,::-1].copy()
 im=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
 ids=tk('In: What action should the robot take to '+gold['task'].lower()+'?\nOut:',return_tensors='pt').input_ids
 if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
 pix=pp(im,return_tensors='pt')['pixel_values'].float()
 def sha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
 j.update(ids_sha256=sha(ids),pixels_sha256=sha(pix),ids_shape=list(ids.shape),pixels_shape=list(pix.shape))
 assert (sha(ids),sha(pix))==(gold['ids_sha256'],gold['pixels_sha256'])
 save('load all original checkpoint tensors to FP32')
 m=OpenVLAForActionPrediction.from_pretrained(base,config=OpenVLAConfig.from_pretrained(base),torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True,local_files_only=True).requires_grad_(False).eval()
 j['parameters']=sum(t.numel() for t in m.parameters());j['parameter_bytes']=sum(t.numel()*t.element_size() for t in m.parameters());assert j['parameters']==7541237184
 save('full model transfer to selected device')
 m=m.to(d);ids=ids.to(d);pix=pix.to(d)
 if mode!='cpu':torch_xla.sync(wait=True)
 save('call original predict_action')
 with (torch.no_grad() if ctx=='no_grad' else torch.inference_mode()):
  a=m.predict_action(input_ids=ids,unnorm_key='libero_spatial',pixel_values=pix,do_sample=False)
 j.update(status='executed',result=np.asarray(a).tolist(),runtime_result_dtype=str(np.asarray(a).dtype))
except Exception as e:
 j.update(status='error',error_type=type(e).__name__,error=str(e)[:3000],traceback=traceback.format_exc()[-5000:])
if mode!='cpu':j.update(device_after=check(),fallback_ops=metrics.executed_fallback_ops())
save();print(j['status'],j['last_stage'],str(j.get('error',j.get('result')))[:260],flush=True)
