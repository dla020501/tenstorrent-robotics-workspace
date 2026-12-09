"""Independent original FP32 Qwen/RVQ policy oracle at explicit checkpoint values.

The original model generates all 27 IDs freely on CPU. No native activations,
adjoints or generated IDs enter this oracle. Checkpoint tensors are model inputs.
"""
import hashlib
import inspect
import json
import time
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from safetensors.torch import load_model
from transformers import Qwen2_5_VLForConditionalGeneration
from vqvae.models.multivqvae import MultiVQVAE
from tenstorrent.prepare_vq_global_mixed_reference import canonical_name


def main(weights_path=None):
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    root=base/'evidence'/('vq_fp32_policy_reference' if weights_path is None else 'vq_mlp_weight_gradient_trained_policy_reference')
    root.mkdir(exist_ok=True)
    report={'passed':False,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'vision_dtype':'float32','language_visible_dtype':'bfloat16','language_compute_dtype':'float32',
        'attention':'SDPBackend.MATH','stage':'loading original FP32 model'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2));start=time.monotonic()
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(source,local_files_only=True,
        dtype=torch.float32,attn_implementation='sdpa').eval().requires_grad_(False)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    parameters={canonical_name(name):p for name,p in model.named_parameters()}
    assert set(parameters)==set(index) and len(parameters)==729
    assert sum(p.numel() for p in parameters.values())==8292166656
    paths=[Path(__file__),Path(inspect.getfile(type(model))),source/'config.json',
           source/'generation_config.json',source/'model.safetensors.index.json']
    if weights_path is not None:
        weights_path=Path(weights_path);export=torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu')
        assert set(export)==set(parameters)
        with torch.no_grad():
            for name,value in export.items():
                assert value.dtype==(torch.float32 if name.startswith('visual.') else torch.bfloat16),name
                assert value.shape==parameters[name].shape,name
                parameters[name].copy_(value.float())
        paths.append(weights_path);report['trained_checkpoint_path']=str(weights_path)
        del export
    else:paths += [source/name for name in sorted(set(index.values()))]
    prepared=Path('outputs/tenstorrent/real_fixture/qwen_inputs.pt')
    sample=torch.load(prepared,weights_only=True)['samples'][0]
    raw={name:value.clone() for name,value in sample['inputs'].items()}
    raw['pixel_values']=raw['pixel_values'].bfloat16().float()
    length=raw['input_ids'].shape[-1];assert length==404
    report.update(stage='original FP32 CPU free greedy generation',sample_key=sample['key'])
    result.write_text(json.dumps(report,indent=2))
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        generated=model.generate(**raw,max_new_tokens=27,do_sample=False,use_cache=True,
            return_dict_in_generate=True,output_scores=True,output_logits=True)
    ids=generated.sequences[:,length:].cpu();assert ids.shape==(1,27)
    scores=torch.stack([value.float().cpu() for value in generated.scores],dim=1)
    logits=torch.stack([value.float().cpu() for value in generated.logits],dim=1)
    assert torch.equal(scores.argmax(-1),ids)
    top=scores.topk(2,dim=-1).values;report['top_two_margins']=(top[:,:,0]-top[:,:,1])[0].tolist()
    del generated,model,parameters
    rvq_source=base/'rvq'
    rvq=MultiVQVAE(**json.loads((rvq_source/'config.json').read_text())).eval().requires_grad_(False)
    load_model(rvq,str(rvq_source/'model.safetensors'),strict=True,device='cpu')
    normalizer_path=rvq_source/'umi_normalizer_wo_downsample_indentity_rot.pt'
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):normalizer=torch.load(normalizer_path,weights_only=True,map_location='cpu')
    tokens=(151643-1-ids).clamp(0,1023)
    with torch.no_grad():
        normalized=rvq.decode(tokens)
        actions=(normalized-normalizer['action']['offset'].float())/normalizer['action']['scale'].float()
    assert torch.isfinite(actions).all()
    evidence=root/'evidence.pt'
    torch.save({'sample_key':sample['key'],'raw_inputs':raw,'ids':ids,'scores':scores,'logits':logits,
                'tokens':tokens,'normalized':normalized,'actions':actions},evidence)
    paths += [prepared,rvq_source/'config.json',rvq_source/'model.safetensors',normalizer_path,
              Path('tenstorrent/prepare_vq_global_mixed_reference.py'),*sorted(Path('vqvae/models').rglob('*.py'))]
    report.update(passed=True,stage='original FP32 policy reference complete',generated_ids=ids[0].tolist(),
        scores_include_generation_processors=True,raw_logits_recorded_separately=True,
        cpu_seconds=time.monotonic()-start,source_sha256={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        evidence_sha256=hashlib.file_digest(evidence.open('rb'),'sha256').hexdigest())
    result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
