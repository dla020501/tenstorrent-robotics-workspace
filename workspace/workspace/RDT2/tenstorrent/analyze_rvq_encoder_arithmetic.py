"""CPU-only decomposition of the retained RVQ convolution and argmin failures.

Recorded native values are used only for local error attribution. Original
end-to-end CPU token labels remain independent and are never replaced.
"""
import hashlib
import json
from functools import partial
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_model
from vqvae.models.multivqvae import MultiVQVAE,select_act_dim
from tenstorrent.prepare_rvq_decode_reference import record


def distance_variants(query,weights):
    q2=query.square().sum(-1,keepdim=True);w2=weights.square().sum(-1)
    product=query@weights.T
    exact_product=(query.double()@weights.double().T).float()
    sequential=torch.zeros_like(product);fused=torch.zeros_like(product)
    for channel in range(query.shape[-1]):
        q,w=query[:,channel,None],weights[None,:,channel]
        sequential=sequential+q*w
        fused=(fused.double()+q.double()*w.double()).float()
    return {'original':q2-2*product+w2,
        'stable':(query[:,None,:]-weights[None,:,:]).square().sum(-1),
        'correctly_rounded_dot':q2-2*exact_product+w2,
        'sequential_dot':q2-2*sequential+w2,
        'fused_sequential_dot':q2-2*fused+w2,
        'vector_reduction_dot':q2-2*(query[:,None,:]*weights[None,:,:]).sum(-1)+w2,
        'fp64_distance':(query.double()[:,None,:]-weights.double()[None,:,:]).square().sum(-1)}


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_encoder_arithmetic_audit';root.mkdir(exist_ok=True)
    fixture=torch.load(base/'evidence/rvq_encode_reference/evidence.pt',weights_only=True,mmap=True)
    recorded=torch.load(base/'evidence/rvq_encode_device/trace_first.pt',weights_only=True,mmap=True)
    name='grip_vqvae.encoder.down_3.downsample.conv';input_name='grip_vqvae.encoder.down_3.block_1'
    native=recorded['actual'][name];expected=recorded['expected'][name]
    inputs=[recorded[k][input_name].reshape(1,6,2048).transpose(1,2).contiguous() for k in ['expected','actual']]
    with safe_open(base/'rvq/model.safetensors',framework='pt',device='cpu') as stream:
        weight=stream.get_tensor(name+'.weight');bias=stream.get_tensor(name+'.bias')
    original=F.conv1d(F.pad(inputs[0],(0,1)),weight,bias,stride=2).transpose(1,2).reshape_as(expected)
    assert torch.equal(original,expected)
    precise=[F.conv1d(F.pad(x.double(),(0,1)),weight.double(),bias.double(),stride=2).transpose(1,2).reshape_as(expected) for x in inputs]
    failures=((native-expected).abs()>2e-4+2e-4*expected.abs()).nonzero()
    convolution={'name':name,'original_cpu_replay_bitwise_equal':True,'strict_failures':[]}
    for index in failures.tolist():
        key=tuple(index);cpu_value=float(expected[key]);native_value=float(native[key])
        convolution['strict_failures'].append({'index':index,'cpu_value':cpu_value,'native_value':native_value,
            'allowed_absolute_error':2e-4+2e-4*abs(cpu_value),'actual_error':native_value-cpu_value,
            'propagated_input_error':float((precise[1]-precise[0])[key]),
            'cpu_local_rounding_error':float((expected.double()-precise[0])[key]),
            'native_local_rounding_error':float((native.double()-precise[1])[key])})
    model=MultiVQVAE(**fixture['config']).eval().requires_grad_(False)
    load_model(model,str(base/'rvq/model.safetensors'),strict=True,device='cpu')
    cases=[];vectors=[]
    with torch.no_grad():
        for case in fixture['cases']:
            start=0;records=[]
            for kind,count in [('pos',6),('rot',2),('grip',1)]:
                component=getattr(model,kind+'_vqvae')
                residual=component.encoder(select_act_dim(case['actions'],kind).transpose(1,2)).transpose(1,2).reshape(3,256)
                for book,quantizer in enumerate(component.vq.quantizers):
                    projected=quantizer.in_proj(residual)
                    query=F.normalize(projected);weights=F.normalize(quantizer.weight)
                    variants=distance_variants(query,weights)
                    vectors.append({'case':case['name'],'quantizer':f'{kind}_vqvae.vq.quantizers.{book}',
                        'query':query.clone(),'weights':weights.clone(),'original_product':query@weights.T,
                        'raw_query':projected.clone(),'raw_weights':quantizer.weight.detach().clone()})
                    chosen=variants['original'].argmin(-1)
                    expected_ids=case['ids'][:,start:start+3*count].reshape(3,count)[:,book]
                    assert torch.equal(chosen,expected_ids)
                    mismatching=[key for key,value in variants.items() if not torch.equal(value.argmin(-1),chosen)]
                    if mismatching:
                        choices={key:value.argmin(-1).tolist() for key,value in variants.items()}
                        rows=[]
                        for row in range(3):
                            candidates=sorted({ids[row] for ids in choices.values()})
                            if len(candidates)>1:
                                rows.append({'row':row,'candidates':candidates,
                                    'distances':{key:[float(value[row,i]) for i in candidates] for key,value in variants.items()}})
                        records.append({'quantizer':f'{kind}_vqvae.vq.quantizers.{book}',
                            'ids':choices,'mismatching_variants':mismatching,'ambiguous_rows':rows})
                    residual=residual-quantizer.decode(chosen)
                start+=3*count
            cases.append({'name':case['name'],'differences':records})
            print(case['name'],sum(len(record['ambiguous_rows']) for record in records),flush=True)
    fp64_trace={}
    handles=[module.register_forward_hook(partial(record,fp64_trace,key)) for key,module in model.named_modules()
        if key in [name,input_name]]
    model.grip_vqvae.encoder.double()
    with torch.no_grad():model.grip_vqvae.encoder(select_act_dim(fixture['cases'][0]['actions'].double(),'grip').transpose(1,2))
    for handle in handles:handle.remove()
    convolution['full_fp64_encoder_differences_at_failed_points']=[{
        'index':index,'original_cpu_fp32_minus_fp64':float((expected.double()-fp64_trace[name])[tuple(index)]),
        'native_fp32_minus_fp64':float((native.double()-fp64_trace[name])[tuple(index)])} for index in failures.tolist()]
    torch.save(vectors,root/'original_quantizer_vectors.pt')
    paths=[Path(__file__),Path('vqvae/models/vq.py'),base/'rvq/model.safetensors',
        base/'evidence/rvq_encode_reference/evidence.pt',base/'evidence/rvq_encode_device/trace_first.pt']
    report={'audit_completed':True,'scope':__doc__,'npu_executions':0,'convolution':convolution,'cases':cases,
        'original_token_gate_waived':False,'strict_tap_gate_waived':False,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(convolution,indent=2),flush=True)


if __name__=='__main__':main()
