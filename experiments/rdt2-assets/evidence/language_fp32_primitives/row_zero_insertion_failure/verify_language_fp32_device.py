"""FP32 language primitives, independent CPU VJPs and exact BF16 RMS regression.

Uses supported 448x3584 language shapes and the full 152064x3584 embedding
table. Token grouping is static metadata; learned arithmetic stays on PCI 5.
These are primitive checks, not qualification of a complete FP32 VQ graph.
"""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.language_fp32 import FP32Embedding,FP32Gain,embedding_metadata
from tenstorrent.sfpu_rms import StreamingRMS,rms
from tenstorrent.vision_fp32 import VisionLinear
from tenstorrent.resident_expert import copy_rectangle
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.detach().double().flatten(),expected.detach().double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def leaf(value,dtype):
    out=ttml.autograd.Tensor.from_numpy(value.detach().float().numpy(),ttnn.TILE_LAYOUT,dtype)
    out.set_requires_grad(True)
    return out


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/language_fp32_primitives'
    root.mkdir(exist_ok=True);result=root/'result.json'
    baseline=root/'prechange/sfpu_rms.py'
    spec=importlib.util.spec_from_file_location('rms_before_fp32_io',baseline)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    files=[Path(__file__),Path('tenstorrent/language_fp32.py'),Path('tenstorrent/sfpu_rms.py'),
        Path('tenstorrent/vision_fp32.py'),Path('tenstorrent/resident_expert.py'),Path('tenstorrent/resident_program.py'),
        *sorted(Path('tenstorrent/kernels').glob('sfpu_rms_*.cpp')),*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'cases':[],
        'thresholds':{'forward_nrmse':0.0001,'gradient_nrmse':0.0001,'gradient_cosine':0.9999999},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'original_cpu_gradient_gates_waived':False}
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();programs={}
        x=torch.randn(1,1,448,3584);seed=torch.randn_like(x)
        xb,db=[ttnn.from_torch(v.bfloat16(),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for v in [x,seed]]
        previous,inv_previous=old.rms(xb);current,inv_current=rms(xb)
        before=old.rms(xb,gradient=db,inverse=inv_previous)[0];after=rms(xb,gradient=db,inverse=inv_current)[0]
        assert torch.equal(ttnn.to_torch(previous),ttnn.to_torch(current))
        assert torch.equal(ttnn.to_torch(before),ttnn.to_torch(after))
        report['bf16_rms_forward_backward_bitwise_unchanged']=True

        report['stage']='FP32 streaming RMS and BF16-stored gain';result.write_text(json.dumps(report,indent=2))
        cpu_x=x.detach().requires_grad_();gain=torch.randn(1,1,1,3584).bfloat16().float().requires_grad_()
        expected=cpu_x*torch.rsqrt(cpu_x.square().mean(-1,keepdim=True)+1e-6)*gain
        expected.backward(seed)
        nx,ng=leaf(cpu_x,ttnn.float32),leaf(gain,ttnn.bfloat16)
        output=FP32Gain.apply(StreamingRMS.apply(nx,1e-6),ng,programs)
        forward=ttnn.to_torch(output.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        output.set_grad(ttnn.from_torch(seed,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));output.backward(False)
        assert nx.get_grad().dtype==ng.get_grad().dtype==ttnn.float32
        report['cases'].append({'name':'rms_gain','forward':error(forward,expected),
            'gradients':{'x':error(ttnn.to_torch(nx.get_grad()),cpu_x.grad),'gain':error(ttnn.to_torch(ng.get_grad()),gain.grad)}})
        context.reset_graph();print(report['cases'][-1],flush=True)

        matrix=(torch.randn(1,1,512,3584)*0.02).bfloat16().float()
        vector=(torch.randn(1,1,1,512)*0.02).bfloat16().float()
        dy=torch.randn(1,1,448,512)
        for stored_dtype in [ttnn.bfloat16,ttnn.float32]:
            report['stage']='FP32 projection with '+str(stored_dtype)+' stored weights';result.write_text(json.dumps(report,indent=2))
            cx=x.detach().requires_grad_();cw=matrix.detach().requires_grad_();cb=vector.detach().requires_grad_()
            expected=torch.nn.functional.linear(cx,cw.reshape(512,3584),cb.reshape(512));expected.backward(dy)
            nx,nw,nb=leaf(cx,ttnn.float32),leaf(cw,stored_dtype),leaf(cb,stored_dtype)
            output=VisionLinear.apply(nx,nw,nb,programs)
            forward=ttnn.to_torch(output.get_value(ttml.autograd.PreferredPrecision.NATIVE))
            output.set_grad(ttnn.from_torch(dy,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));output.backward(False)
            assert all(p.get_grad().dtype==ttnn.float32 for p in [nx,nw,nb])
            record={'name':'projection_'+str(stored_dtype),'forward':error(forward,expected),
                'gradients':{n:error(ttnn.to_torch(a.get_grad()),b.grad) for n,a,b in zip(['x','weight','bias'],[nx,nw,nb],[cx,cw,cb])}}
            report['cases'].append(record);context.reset_graph();print(record,flush=True)

        report['stage']='full-vocabulary FP32 embedding VJP';result.write_text(json.dumps(report,indent=2))
        reference=torch.load(assets/'evidence/vq_global_fp32_reference/evidence.pt',weights_only=True,mmap=True)
        ids=reference['raw_inputs'][0]['input_ids'];ids=torch.nn.functional.pad(ids,(0,448-ids.shape[-1])).clone()
        ids[0,:3]=torch.tensor([31,32,152063]);metadata=embedding_metadata(ids,3584,device)
        unique,inverse=torch.unique(ids[0],sorted=True,return_inverse=True)
        bank=(torch.randn(len(unique),3584)*0.1).bfloat16()
        table=ttnn.zeros((1,1,152064,3584),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        native_bank=ttnn.from_torch(bank.reshape(1,1,*bank.shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        sequence=ProgramSequence()
        for index,token in enumerate(unique.tolist()):
            copy_rectangle(native_bank,1,3584,sequence,source_row=index%32,destination=table,destination_row=token%32,
                source_tile=(index//32)*112,destination_tile=(token//32)*112)
        dispatch_program(sequence.tensors,sequence.phases,programs)
        weight=ttml.autograd.create_tensor(table,True)
        tokens=ttml.autograd.Tensor.from_numpy(ids.to(torch.uint32).numpy(),ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32);tokens.set_requires_grad(False)
        expected_bank=bank.float().requires_grad_();dy=torch.randn(1,1,448,3584)
        expected=torch.nn.functional.embedding(inverse.reshape(1,1,448),expected_bank);expected.backward(dy)
        output=FP32Embedding.apply(tokens,weight,metadata,programs)
        forward=ttnn.to_torch(output.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        output.set_grad(ttnn.from_torch(dy,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));output.backward(False)
        assert weight.get_grad().dtype==ttnn.float32
        actual=ttnn.to_torch(weight.get_grad()).reshape(152064,3584)
        record={'name':'embedding_full_152064x3584','forward':error(forward,expected),
            'gradients':{'weight_used_rows':error(actual[unique],expected_bank.grad)},'unique_tokens':len(unique)}
        actual[unique]=0;assert not torch.count_nonzero(actual)
        record['all_unused_vocabulary_gradients_exactly_zero']=True;report['cases'].append(record)
        context.reset_graph();print(record,flush=True)
        report['passed']=all(c['forward']['nrmse']<=0.0001 and all(e['nrmse']<=0.0001 and e['cosine']>=0.9999999
            for e in c['gradients'].values()) for c in report['cases'])
        report['stage']='complete' if report['passed'] else 'primitive numerical gates remain open'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],report['cases']


if __name__=='__main__':main()
