"""Pinned 4.51.3 CPU greedy VQ action-token reference for one real robot input."""
import hashlib
import json
import sys
import time
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()


def main():
    sys.path.insert(0,'/data/s2/minseok/rdt2-assets/reference/vq_optimizer_groups/site')
    import torch
    import transformers
    from transformers import Qwen2_5_VLForConditionalGeneration
    assert transformers.__version__=='4.51.3'
    torch.set_num_threads(4)
    source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    fixture=torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt',weights_only=True)['samples'][0]
    raw=fixture['inputs'];length=raw['input_ids'].shape[-1];assert length==404
    output=Path('/data/s2/minseok/rdt2-assets/evidence/vq_greedy_reference');output.mkdir(exist_ok=True)
    report={'passed':False,'scope':__doc__,'npu_access_denied':True,'sample_key':fixture['key'],'prompt_tokens':length,
        'reference_transformers':transformers.__version__,'stage':'loading pinned BF16 CPU model','npu_executions':0}
    result=output/'result.json';result.write_text(json.dumps(report,indent=2));start=time.monotonic()
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(source,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map='cpu',local_files_only=True).eval()
    report['stage']='CPU greedy decode of 27 action IDs';result.write_text(json.dumps(report,indent=2))
    inputs={k:v for k,v in raw.items() if k in ['input_ids','attention_mask','pixel_values','image_grid_thw']}
    with torch.no_grad():
        generated=model.generate(**inputs,max_new_tokens=27,do_sample=False,use_cache=True,
            return_dict_in_generate=True,output_scores=True)
    ids=generated.sequences[:,length:];assert ids.shape==(1,27),ids
    scores=torch.stack([s.float().cpu() for s in generated.scores],dim=1)
    margins=scores.topk(2,dim=-1).values
    assert torch.equal(scores.argmax(-1),ids)
    evidence=output/'evidence.pt'
    torch.save({'raw_inputs':raw,'ids':ids.cpu(),'scores':scores},evidence)
    files=[Path(__file__),Path(transformers.__file__).parent/'models/qwen2_5_vl/modeling_qwen2_5_vl.py',source/'config.json']
    report.update(passed=True,stage='27 CPU greedy IDs and scores recorded',ids=ids[0].tolist(),
        top_two_margins=(margins[:,:,0]-margins[:,:,1])[0].tolist(),cpu_seconds=time.monotonic()-start,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        evidence_sha256=hashlib.file_digest(evidence.open('rb'),'sha256').hexdigest())
    result.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
