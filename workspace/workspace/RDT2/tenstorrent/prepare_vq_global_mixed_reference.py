"""Independent full-checkpoint mixed-precision VQ gradient oracle on real shards.

The original HF graph runs FP32 vision and BF16 language, matching the current
native training recipe. No native activations or adjoints enter this graph.
Each original microbatch VJP is accumulated in FP32 with supervised-token
weights, preserving the production gradient-accumulation order.
"""
import hashlib
import inspect
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import transformers
from safetensors import safe_open
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.vq_data import original_vq_collator


def canonical_name(name):
    if name.startswith('model.visual.'):return name.removeprefix('model.')
    if name.startswith('model.language_model.'):return 'model.'+name.removeprefix('model.language_model.')
    return name


def capture_vision(module,args,output):
    module.observed=output.pooler_output
    module.observed.retain_grad()


def main(language_dtype=torch.bfloat16):
    torch.set_num_threads(4);torch.manual_seed(20261105)
    assert language_dtype in (torch.bfloat16,torch.float32)
    assets=Path('/data/s2/minseok/rdt2-assets')
    root=assets/'evidence'/('vq_global_mixed_reference' if language_dtype==torch.bfloat16 else 'vq_global_fp32_reference')
    root.mkdir(exist_ok=True)
    report={'passed':False,'npu_executions':0,'scope':__doc__,'vision_dtype':'float32','language_dtype':str(language_dtype),
        'attention':'SDPBackend.MATH','gradient_accumulation_dtype':'float32','stage':'loading original model','microbatches':[]}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,
        dtype=language_dtype,attn_implementation='sdpa').eval().requires_grad_(True)
    model.model.visual.float()
    parameters={canonical_name(name):p for name,p in model.named_parameters()}
    index=json.loads((assets/'rdt2_vq/model.safetensors.index.json').read_text())['weight_map']
    assert set(parameters)==set(index) and len(parameters)==729
    assert sum(p.numel() for p in parameters.values())==8292166656
    assert all(p.dtype==(torch.float32 if n.startswith('visual.') else language_dtype) for n,p in parameters.items())
    checkpoint_hashes={}
    for shard in sorted(set(index.values())):
        path=assets/'rdt2_vq'/shard
        with path.open('rb') as stream:checkpoint_hashes[str(path)]=hashlib.file_digest(stream,'sha256').hexdigest()
        with safe_open(path,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                stored=stream.get_tensor(name)
                assert torch.equal(parameters[name].detach().to(stored.dtype),stored),name
    model.model.visual.register_forward_hook(capture_vision)
    data=RobotShardStream(sorted((assets/'bimanual_ur5e/shards').glob('shard-*.tar')),
        assets/'bimanual_ur5e/instructions.json',20261105)
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    processor.tokenizer.add_tokens(['<action>'],special_tokens=True)
    collate=original_vq_collator(processor,data.instructions)
    prepared=[]
    for index in data.indices(2):
        sample=data[index];raw=dict(collate([sample]))
        count=int((raw['labels'][:,1:]!=-100).sum());assert count==33
        # The native conditioner stages the processor pixels as BF16 before
        # promoting them for its FP32 vision tower. Preserve those exact inputs.
        raw['pixel_values']=raw['pixel_values'].bfloat16().float().requires_grad_()
        prepared.append((sample['key'],raw,count))
    assert [key for key,_,_ in prepared]==['717814','716471']
    total=sum(count for _,_,count in prepared)
    sums={};evidence={'keys':[],'raw_inputs':[],'losses':[],'pixel_gradients':[],'features':[],
        'feature_gradients':[],'selected_logits':[],'final_hidden':[],'supervised_token_counts':[]}
    for micro,(key,raw,count) in enumerate(prepared):
        model.zero_grad(set_to_none=True)
        report['stage']=f'original full model forward/backward microbatch {micro+1}'
        result.write_text(json.dumps(report,indent=2))
        with sdpa_kernel(SDPBackend.MATH):
            outputs=model(**raw,use_cache=False,output_hidden_states=True)
            outputs.loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values())
        factor=count/total
        for name,p in parameters.items():
            scaled=p.grad.float()*factor
            sums[name]=sums[name]+scaled if name in sums else scaled
        selected=(raw['labels'][0,1:]!=-100).nonzero().flatten()
        evidence['keys'].append(key)
        evidence['raw_inputs'].append({k:v.detach() for k,v in raw.items()})
        evidence['losses'].append(float(outputs.loss.detach()))
        evidence['pixel_gradients'].append(raw['pixel_values'].grad.detach())
        evidence['features'].append(model.model.visual.observed.detach())
        evidence['feature_gradients'].append(model.model.visual.observed.grad.detach())
        evidence['selected_logits'].append(outputs.logits[:,selected].detach())
        evidence['final_hidden'].append(outputs.hidden_states[-1].detach())
        evidence['supervised_token_counts'].append(count)
        report['microbatches'].append({'key':key,'loss':evidence['losses'][-1],'supervised_tokens':count,
            'gradient_tensors':len(parameters),'pixel_gradient_finite':bool(torch.isfinite(raw['pixel_values'].grad).all())})
        result.write_text(json.dumps(report,indent=2));print(report['microbatches'][-1],flush=True)
        del outputs
    evidence['gradients']=sums
    report['stage']='saving independent full-model gradients';result.write_text(json.dumps(report,indent=2))
    torch.save(evidence,root/'evidence.pt')
    paths=[Path(__file__),Path('train.py'),Path('tenstorrent/vq_data.py'),Path('tenstorrent/shard_data.py'),
        Path(inspect.getfile(type(model))),assets/'rdt2_vq/config.json',assets/'rdt2_vq/model.safetensors.index.json']
    report.update(passed=True,stage='complete',parameter_values=8292166656,parameter_tensors=729,
        dataset_fingerprint=data.fingerprint,checkpoint_hashes=checkpoint_hashes,
        torch_version=torch.__version__,transformers_version=transformers.__version__,
        raw_pixels='BF16 processor values promoted to FP32, identical to native conditioner staging',
        gradient_norm_fp64=sum(float(v.double().square().sum()) for v in sums.values())**0.5,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        evidence_bytes=(root/'evidence.pt').stat().st_size)
    result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
