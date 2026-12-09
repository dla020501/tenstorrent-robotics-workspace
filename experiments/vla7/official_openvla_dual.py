from pathlib import Path
import os,sys,json,torch,traceback,h5py,numpy as np,hashlib
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer
import ttnn
from sim_eval import evaluate
root=Path(__file__).resolve().parent;source=root/'src/tt-metal'
ttnn.__path__.append(str(source/'ttnn/ttnn'));sys.path.insert(0,str(source))
from models.experimental.openvla.tt.open_vla import TTOpenVLAForActionPrediction,OpenVLAConfig
sys.path.insert(0,str(root/'src/openvla/prismatic/extern'))
from hf.processing_prismatic import PrismaticImageProcessor
base=root/'downloads/openvla-7b-finetuned-libero-spatial'
output=Path('/workspace/workspace/outputs/vla7/official_openvla_dual.json')
row=dict(scope='Patched Tenstorrent OpenVLA, including prefill token alignment, cached zero tensors for identical KV reset, Q/K layout conversion for Meta RoPE and explicit eval mode. Two-chip Blackhole mesh, official automatic BF16 attention preset, fine-tuned Spatial weights from all four local HF shards, original processor and tokenizer, KV reset per inference.')
torch.set_num_threads(4)
cache=root/'generated/official-openvla-dual';cache.mkdir(exist_ok=True);os.chdir(cache)
device=None
try:
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,2),physical_device_ids=[0,1])
    weights={}
    for f in sorted(base.glob('model-*.safetensors')):weights.update(load_file(f))
    cfg=OpenVLAConfig.from_pretrained(base);row['checkpoint_keys']=len(weights)
    from transformers import AutoConfig
    from unittest.mock import patch
    import copy
    original_config=AutoConfig.from_pretrained
    def public_config(name,*args,**kwargs):
        if str(name)=='meta-llama/Llama-2-7b-hf':return copy.deepcopy(cfg.text_config)
        return original_config(name,*args,**kwargs)
    original_tokenizer=AutoTokenizer.from_pretrained
    def public_tokenizer(name,*args,**kwargs):
        return original_tokenizer(base if str(name)=='meta-llama/Llama-2-7b-hf' else name,*args,**kwargs)
    with patch.object(AutoConfig,'from_pretrained',side_effect=public_config),patch.object(AutoTokenizer,'from_pretrained',side_effect=public_tokenizer):
        model=TTOpenVLAForActionPrediction(cfg,ttnn_device=device,local_state_dict=weights).to('cpu',dtype=torch.bfloat16)
    model.eval()
    model._skip_kv_reset=False
    tokenizer=AutoTokenizer.from_pretrained(base);processor=PrismaticImageProcessor.from_pretrained(base)
    def action(task,img,wrist,state):
        im=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
        prompt='In: What action should the robot take to '+task.lower()+'?\nOut:'
        ids=tokenizer(prompt,return_tensors='pt').input_ids
        if ids[0,-1]!=29871:ids=torch.cat((ids,torch.tensor([[29871]])),1)
        pixels=processor(im,return_tensors='pt')['pixel_values'].bfloat16()
        with torch.no_grad():raw,tokens=model.predict_action(input_ids=ids,pixel_values=pixels,unnorm_key='libero_spatial',do_sample=False,use_cache=False,return_tokens=True)
        if 'heldout_token_ids' not in row:
            row['heldout_token_ids']=tokens
            row['ids_sha256']=hashlib.sha256(ids.view(torch.uint8).contiguous().numpy().tobytes()).hexdigest()
            row['pixels_sha256']=hashlib.sha256(pixels.view(torch.uint8).contiguous().numpy().tobytes()).hexdigest()
        a=np.array(raw).reshape(-1);a[6]=-np.sign(2*a[6]-1)
        return a[None].astype('float32')
    p=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
    with h5py.File(p) as f:a=action(p.stem.removesuffix('_demo').replace('_',' '),f['data/demo_11/obs/agentview_rgb'][32][::-1,::-1],None,None)
    row['heldout_action']=a.tolist()
    reference=np.array(json.loads((output.parent/'openvla.json').read_text())['same_weights']['cpu']);row['mae6_against_hf_cpu']=float(np.abs(a[:,:6]-reference[:,:6]).mean())
    output.write_text(json.dumps(row,indent=2));row.update(evaluate(action,'libero_spatial'))
except Exception as exc:row['error']=str(exc).split('backtrace:')[0];traceback.print_exc()
finally:
    output.write_text(json.dumps(row,indent=2))
    if device is not None:ttnn.close_mesh_device(device)
