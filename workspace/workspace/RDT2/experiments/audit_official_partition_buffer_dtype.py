import sys
sys.path.insert(0,'/workspace/workspace/RDT2')
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
import json,torch
from pathlib import Path
from transformers import Qwen2_5_VLForConditionalGeneration
r=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
torch.set_num_threads(16);torch.set_num_interop_threads(1)
b=torch.load(r/'inputs/batch_000000001.pt',weights_only=True,mmap=True);raw=b['raw']
m=Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cpu',local_files_only=True).eval()
before_buffers={n:str(v.dtype) for n,v in m.named_buffers()}
m.to(dtype=torch.bfloat16)
after_buffers={n:str(v.dtype) for n,v in m.named_buffers()}
outputs=[]
with torch.no_grad():
 for n in [1,2]:
  count=int(raw['image_grid_thw'][:n].prod(dim=1).sum())
  x={'input_ids':raw['input_ids'][:n],'attention_mask':raw['attention_mask'][:n],'image_grid_thw':raw['image_grid_thw'][:n],'pixel_values':raw['pixel_values'][:count]}
  y=m(**x,use_cache=True);outputs.append([(a[:1].clone(),v[:1].clone()) for a,v in [y.past_key_values[i] for i in range(14)]]);del y
rows=[]
for layer,pairs in enumerate(zip(outputs[0],outputs[1],b['cpu_diagnostic_first_sample_cache'])):
 for kind,values in zip(['K','V'],zip(*pairs)):
  a,c,stored=[t.float() for t in values]
  rows.append({'layer':layer,'kind':kind,'split16_vs_actual_split16_bitwise':torch.equal(a,stored),'batch2_vs_split16_NRMSE':float((a-c).norm()/a.norm()),'batch2_vs_split16_max_abs':float((a-c).abs().max())})
report={'completed':True,'threads':16,'CPU_process_NPU_access_denied':True,'same_threads_control':True,'before_move_buffers':before_buffers,'after_move_buffers':after_buffers,'replicates_actual_trainer_to_dtype':True,'original_probe_threads':4,'actual_trainer_threads':16,'scope':'actual first augmented example; both16 threads and model.to(BF16), matching actual trainer buffers; per-image versus batch2 and stored training','all_split16_reproduced_training_bitwise':all(v['split16_vs_actual_split16_bitwise'] for v in rows),'max_KV_NRMSE':max(v['batch2_vs_split16_NRMSE'] for v in rows),'max_KV_absolute_difference':max(v['batch2_vs_split16_max_abs'] for v in rows),'cases':rows}
(r/'CPU_feature_partition_buffer_dtype.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
