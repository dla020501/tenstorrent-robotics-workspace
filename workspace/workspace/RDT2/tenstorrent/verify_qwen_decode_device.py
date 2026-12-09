"""Native cached VQ generation versus full native causal recomputation.

Checks a real image prefix, 27 freely selected IDs, every layer's K/V, and
the logical 416-token boundary in a fixed 448 bucket. CPU greedy IDs are reported separately: BF16
ties may change a free-running trajectory. RVQ action decoding is not covered.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig


def compare(actual,expected):
    a,b=actual.float(),expected.float()
    return {'bitwise_exact':torch.equal(actual.contiguous().view(torch.uint8),expected.contiguous().view(torch.uint8)),
        'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'max_abs':float((a-b).abs().max())}


def main(fp32=False):
    torch.set_num_threads(4)
    source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    base=Path('/data/s2/minseok/rdt2-assets/evidence')
    root=base/('qwen_decode_fp32_device' if fp32 else 'qwen_decode_device');root.mkdir(exist_ok=True)
    reference_root=base/('vq_fp32_policy_reference' if fp32 else 'vq_greedy_reference')
    assert json.loads((reference_root/'result.json').read_text())['passed']
    reference=torch.load(reference_root/'evidence.pt',weights_only=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted(set(index.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                value=stream.get_tensor(name)
                weights[name]=value.float() if fp32 and name.startswith('visual.') else value
    assert set(weights)==set(index)
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    import ttnn
    import ttml
    from ttml.common.utils import no_grad
    from tenstorrent.qwen_decode import NativeQwenDecode
    from tenstorrent.qwen_metadata import prepare_metadata
    from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
    from tenstorrent.verify_fusion_device import device_handles
    qualified=json.loads((base/'vq_global_bilateral_production_device/result.json').read_text());assert qualified['passed']
    sources={**qualified['source_sha256'],**{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path('tenstorrent/qwen_decode.py')]}}
    for name,digest in sources.items():assert hashlib.file_digest(open(name,'rb'),'sha256').hexdigest()==digest,name
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
        'threshold':'cached hidden/logits and every valid K/V element bitwise equal to full native recomputation',
        'rvq_actions_qualified':False,'stage':'opening device','fp32_compute':fp32,
        'source_sha256':sources}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        model=TTMLQwenConditioner(config,weights,vision_dtype=ttnn.float32 if fp32 else ttnn.bfloat16,
            language_compute_dtype=ttnn.float32 if fp32 else ttnn.bfloat16);del weights
        for parameter in model.parameters.values():parameter.set_requires_grad(False)
        decoder=NativeQwenDecode(model)
        report['stage']='native image prefill and free greedy generation';result.write_text(json.dumps(report,indent=2))
        if fp32:
            scores=[];ids=[];logits=decoder.prefill(reference['raw_inputs'])
            for step in range(27):
                scores.append(ttnn.to_torch(logits).reshape(1,-1).clone())
                chosen=ttnn.argmax(ttnn.to_layout(logits,ttnn.ROW_MAJOR_LAYOUT),dim=-1,keepdim=True)
                token=int(ttnn.to_torch(chosen).reshape(-1)[0]);ids.append(token)
                if step<26:logits=decoder.append(token)
            scores=torch.stack(scores,dim=1)
            report['cpu_free_greedy_ids_exact']=ids==reference['ids'][0].tolist()
            report['cpu_raw_logits']=compare(scores,reference['logits'])
            report['cpu_raw_logit_prefixes_identical']=report['cpu_free_greedy_ids_exact']
        else:native_ids,ids=decoder.greedy(reference['raw_inputs'],27)
        if not fp32:assert ttnn.to_torch(native_ids).reshape(-1).tolist()==ids
        report['generated_ids']=ids;report['cpu_greedy_ids']=reference['ids'][0].tolist()
        report['cpu_greedy_exact_ids']=sum(a==b for a,b in zip(ids,report['cpu_greedy_ids']))
        assert decoder.length==430 and decoder.cache[0][0].shape[-2]==448
        report['stage']='full native 430-token recomputation with identical chosen prefix';result.write_text(json.dumps(report,indent=2))
        cached_hidden=ttnn.to_torch(decoder.hidden)
        cached_logits=ttnn.to_torch(decoder.logits())
        assert ids[-1]==int(cached_logits.argmax(-1).reshape(-1)[0])
        report['final_native_argmax_matches_independent_cpu_reduction']=True
        cached_kv=[[ttnn.to_torch(value)[:,:,:decoder.length].clone() for value in pair] for pair in decoder.cache]
        with no_grad():
            text,_=prepare_metadata(config,decoder.raw,language_dtype=torch.float32 if fp32 else torch.bfloat16)
            tokens,rotations,mask,image_metadata,length=model.language.prepare_inputs(text)
            embedded=model.language.embed(tokens,decoder.features,image_metadata)
            hidden,cache=model.language.forward(embedded,rotations,mask,True)
            logits=model.language.last_logits(hidden,length)
        report['hidden']=compare(cached_hidden,ttnn.to_torch(hidden.get_value(ttml.autograd.PreferredPrecision.NATIVE))[:,:,length-1:length])
        report['logits']=compare(cached_logits,ttnn.to_torch(logits.get_value(ttml.autograd.PreferredPrecision.NATIVE)))
        report['cache']=[[compare(observed,ttnn.to_torch(value.get_value(ttml.autograd.PreferredPrecision.NATIVE))[:,:,:length])
            for observed,value in zip(pair,expected)] for pair,expected in zip(cached_kv,cache)]
        report['passed']=report['hidden']['bitwise_exact'] and report['logits']['bitwise_exact'] and all(e['bitwise_exact'] for pair in report['cache'] for e in pair)
        report['cache_recomputation_bitwise_exact']=report['passed']
        if fp32:report['passed'] &= report['cpu_free_greedy_ids_exact'] and report['cpu_raw_logits']['nrmse']<=1e-4
        report['logical_sequence_crossed_416_boundary']=True
        report['attention_bucket_fixed_at_448']=True
        evidence={'native_ids':ids,'cached_hidden':cached_hidden,'cached_logits':cached_logits}
        if fp32:evidence['raw_logits']=scores
        torch.save(evidence,root/'evidence.pt')
        report['stage']='complete' if report['passed'] else 'cached/native recomputation mismatch'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));assert report['passed']


if __name__=='__main__':main()
