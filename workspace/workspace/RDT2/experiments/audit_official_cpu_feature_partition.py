"""Measure the CPU memory workaround against a genuine batched forward.

Two actual augmented images are small enough for the official vision SDPA
block-diagonal attention. Compare its first example's14 selected KV layers
with the per-image features recorded during actual CPU training.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

from pathlib import Path
import json
import torch
from transformers import Qwen2_5_VLForConditionalGeneration


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    target=root/'CPU_feature_partition_comparison.json';assert not target.exists()
    batch=torch.load(root/'inputs/batch_000000001.pt',weights_only=True,mmap=True)
    raw=batch['raw'];patches=int(raw['image_grid_thw'][:2].prod(dim=1).sum())
    inputs={'input_ids':raw['input_ids'][:2],'attention_mask':raw['attention_mask'][:2],
        'image_grid_thw':raw['image_grid_thw'][:2],'pixel_values':raw['pixel_values'][:patches]}
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cpu',local_files_only=True).eval()
    with torch.no_grad():outputs=model(**inputs,use_cache=True)
    rows=[]
    for layer,expected in enumerate(batch['cpu_diagnostic_first_sample_cache']):
        for kind,a,b in zip(['K','V'],outputs.past_key_values[layer],expected):
            a,b=a[:1].float(),b.float();assert torch.isfinite(a).all()
            rows.append({'layer':layer,'kind':kind,'bitwise_equal':torch.equal(a,b),
                'NRMSE':float((a-b).norm()/b.norm()),'max_abs':float((a-b).abs().max())})
    report={'completed':True,'comparison':'original CPU SDPA batch2 versus actual training per-image forward, first example',
        'CPU_process_NPU_access_denied':True,'NPU_executions':0,'cases':rows,
        'all14_selected_KV_layers_bitwise_equal':all(row['bitwise_equal'] for row in rows),
        'max_KV_NRMSE':max(row['NRMSE'] for row in rows),'max_KV_absolute_difference':max(row['max_abs'] for row in rows)}
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key!='cases'},indent=2),flush=True)


if __name__=='__main__':main()
