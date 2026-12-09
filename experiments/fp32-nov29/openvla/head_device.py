"""Test matrix and vector FP32 OpenVLA logits on seven fresh full CPU FP32 hidden states."""
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import ttnn
from transformers import AutoTokenizer
from safetensors import safe_open

root=Path(__file__).resolve().parent
ref=json.loads((root/'cpu_fp32.json').read_text())
base=Path(ref['checkpoint'])
packed=torch.load(root/'head_inputs.pt',weights_only=True)
h,w=packed['hidden'],packed['action_rows']
torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
assert h.shape==(7,4096) and w.shape==(256,4096)
from fp32_head_ops import metric, cpu_tree, vector, matrix
def ckpt_weight(key):
    shard=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'][key]
    with safe_open(base/shard,framework='pt',device='cpu') as f:
        return f.get_tensor(key).float()
def emit():
    (root/'head_device.json').write_text(json.dumps(result,indent=2))
def short_error(e):
    return str(e).split('backtrace:')[0].split('Backtrace:')[0][:1600]
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
result=dict(tt_visible_devices=os.environ['TT_VISIBLE_DEVICES'],pci_nodes=sorted({
    str(f.resolve()) for f in Path('/proc/self/fd').iterdir() if '/dev/tenstorrent/' in str(f.resolve())}),
    logical_head_logit_count=7*256,counts_shape={'positions':7,'head_rows':256,'hidden':4096},
    scope='Teacher-forced head on hidden states from full FP32 CPU greedy prefixes; backbone ran on CPU.')
try:
    expected=packed['reference_logits']
    for name,op in [('matrix',matrix),('vector_tree',vector)]:
        try:
            start=time.perf_counter()
            actual=op(h,w,device)
            ttnn.synchronize_device(device)
            sec=time.perf_counter()-start
            result[name]=dict(output_dtype=str(actual.dtype),seconds_including_transfer_and_first_compile=sec,
                vs_actual_cpu_logits=metric(actual,expected),vs_same_cpu_binary_tree=metric(actual,cpu_tree(h,w)),
                candidate_ids=(actual.argmax(-1)+31744).tolist(),reference_ids=packed['full_token_ids'],
                same_tokens=int(((actual.argmax(-1)+31744)==torch.tensor(packed['full_token_ids'])).sum()))
            torch.save(actual,root/(name+'_logits.pt'))
        except Exception as e:result[name]={'error':short_error(e)};print(name,str(e),flush=True)
        emit()
    # These 23rd-mantissa-bit values would all become exactly one in BF16 or TF32.
    # Positive cancellation isolates low-bit products, exercising the very same vector/matrix operators.
    bh=torch.zeros(1,32,dtype=torch.float32)
    bw=torch.zeros(32,32,dtype=torch.float32)
    bh[0,:2]=torch.tensor([1+2.0**-20,1])
    bw[:,0]=1
    bw[:,1]=-1
    for name,op in [('matrix',matrix),('vector_tree',vector)]:
        if 'error' not in result[name]:
            try:
                low=op(bh,bw,device)
                result[name]['low_bit_probe_first']=low[0,0].item()
                result[name]['low_bit_expected']=2.0**-20
            except Exception as e:result[name]['low_bit_probe_error']=short_error(e)
    emit()
    # The native language input path calls the single-chip embedding operator with the whole checkpoint table.
    try:
        prompt='In: What action should the robot take to '+ref['task'].lower()+'?\nOut:'
        ids=AutoTokenizer.from_pretrained(base,local_files_only=True)(prompt,return_tensors='pt').input_ids
        if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
        assert hashlib.sha256(ids.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()==ref['ids_sha256']
        emb=ckpt_weight('language_model.model.embed_tokens.weight')
        t_ids=ttnn.from_torch(ids.to(torch.int32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        t_emb=ttnn.from_torch(emb,dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        result['native_embedding']={'table_shape':list(emb.shape),'input_ids':ids.tolist(),'weight_dtype':str(t_emb.dtype)}
        calculated=ttnn.to_torch(ttnn.embedding(t_ids,t_emb,layout=ttnn.TILE_LAYOUT))
        result['native_embedding']['output_dtype']=str(calculated.dtype)
    except Exception as e:result.setdefault('native_embedding',{})['error']=short_error(e)
    emit()
finally:
    ttnn.close_mesh_device(device)
