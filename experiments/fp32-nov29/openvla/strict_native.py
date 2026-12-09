"""Attempt the native full OpenVLA constructor while enforcing no floating type narrowing.

The guard detects a software precision boundary; the native embedding test, run
separately without a guard, directly detects the TTNN validation restriction.
"""
from pathlib import Path
import copy
import inspect
import json
import os
import sys
import traceback
from unittest.mock import patch
import torch
import ttnn
from safetensors.torch import load_file
from transformers import AutoConfig,AutoTokenizer

root=Path(__file__).resolve().parent
source=Path('/data/s2/minseok/vla7/src/tt-metal')
base=Path('/data/s2/minseok/vla7/downloads/openvla-7b-finetuned-libero-spatial')
ttnn.__path__.append(str(source/'ttnn/ttnn'))
sys.path.insert(0,str(source))
from models.experimental.openvla.tt.open_vla import TTOpenVLAForActionPrediction,OpenVLAConfig,get_LLama2OpenVLAArgs
torch.set_num_threads(4)
os.environ['HF_MODEL']='meta-llama/Llama-2-7b-hf'
cache=root/'fresh-native-cache'
cache.mkdir(exist_ok=True)
os.chdir(cache)
result=dict(requested='FP32 for all floating model and accelerator tensors; UINT32 token ids allowed',stage='load')
orig_autocfg=AutoConfig.from_pretrained
orig_autotok=AutoTokenizer.from_pretrained
orig_from_torch=ttnn.from_torch
config=OpenVLAConfig.from_pretrained(base)
def cfg(name,*a,**kw):
    return copy.deepcopy(config.text_config) if str(name)=='meta-llama/Llama-2-7b-hf' else orig_autocfg(name,*a,**kw)
def tok(name,*a,**kw):
    return orig_autotok(base if str(name)=='meta-llama/Llama-2-7b-hf' else name,*a,**kw)
class Narrowing(Exception):
    pass
def enforce(tensor,*a,**kw):
    dtype=kw.get('dtype')
    if tensor.is_floating_point() and (dtype not in (None,ttnn.float32) or tensor.dtype!=torch.float32):
        result['first_narrowing']=dict(host_dtype=str(tensor.dtype),requested_tt_dtype=str(dtype),shape=list(tensor.shape),
             traceback=traceback.format_stack(limit=6))
        raise Narrowing('native constructor requests reduced precision: '+str(dtype))
    return orig_from_torch(tensor,*a,**kw)

device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
try:
    from types import SimpleNamespace
    try:get_LLama2OpenVLAArgs({}).weight_cache_path(SimpleNamespace(model_cache_path=cache),ttnn.float32)
    except Exception as e:result['stock_config_float32_cache_error']=type(e).__name__+': '+str(e)
    weights={}
    for f in sorted(base.glob('model-*.safetensors')):
        weights.update({k:v.float() if v.is_floating_point() else v for k,v in load_file(f).items()})
    result.update(state_keys=len(weights),state_floating_types=sorted({str(v.dtype) for v in weights.values() if v.is_floating_point()}))
    result['stage']='construct TTOpenVLAForActionPrediction with FP32 state dictionary'
    with patch.object(ttnn,'from_torch',enforce),patch.object(AutoConfig,'from_pretrained',side_effect=cfg),patch.object(AutoTokenizer,'from_pretrained',side_effect=tok):
        m=TTOpenVLAForActionPrediction(config,ttnn_device=device,local_state_dict=weights)
    result['unexpected_constructor_success']=True
except Exception as e:result['exception_type']=type(e).__name__;result['exception']=str(e).split('backtrace:')[0][:1000]
finally:
    ttnn.close_mesh_device(device)
    (root/'native_attempt.json').write_text(json.dumps(result,indent=2))
