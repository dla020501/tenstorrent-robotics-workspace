"""Resident projected self/cross FM attention, native forward and every VJP."""
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.checkpoint_layout import to_ttml_layout
from tenstorrent.native_program import NativeProgram
from tenstorrent.persistent_attention import PersistentAttention
from tenstorrent.projected_attention import ProjectedSelfAttention,ProjectedCrossAttention
from tenstorrent.resident_program import dispatch_program
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.ttml_ops import PreciseGain,PreciseRMS
from tenstorrent.verify_fusion_device import device_handles


def separate_attention(inputs,mask,norms,sums,programs,cross):
    if cross:
        x,wq,qgain,wo,k,v=inputs
        q=ttml.ops.multi_head_utils.split_heads(DirectLinear.apply(x,wq,None,sums),8)
    else:
        x,wq,wkv,qgain,kgain,wo=inputs
        q,k,v=ttml.ops.multi_head_utils.grouped_heads_creation(
            DirectLinear.apply(x,wq,None,sums),DirectLinear.apply(x,wkv,None,sums),8,4)
        k=PreciseGain.apply(PreciseRMS.apply(k,norms),kgain,sums)
    q=PreciseGain.apply(PreciseRMS.apply(q,norms),qgain,sums)
    attended=PersistentAttention.apply(q,k,v,mask,programs)
    return DirectLinear.apply(ttml.ops.multi_head_utils.heads_fusion(attended),wo,None,sums)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261106)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/projected_attention_trainable_kv_device')
    root.mkdir(exist_ok=True)
    checkpoint=Path('outputs/tenstorrent/checkpoint')
    weights=torch.load((checkpoint/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    self_cpu=[torch.randn(1,1,32,1024).bfloat16(),*[to_ttml_layout('model.blocks.0.attn.'+n+'.weight',
        weights['model.blocks.0.attn.'+n+'.weight'],4,128).bfloat16() for n in ['wq','wkv','norm_q','norm_k','wo']]]
    cross_cpu=[self_cpu[0],*[to_ttml_layout('model.blocks.0.cross_attn.'+n+'.weight',
        weights['model.blocks.0.cross_attn.'+n+'.weight'],4,128).bfloat16() for n in ['wq','norm_q','wo']],
        torch.randn(1,4,416,128).bfloat16(),torch.randn(1,4,416,128).bfloat16()]
    seed_cpu=torch.randn_like(self_cpu[0])
    program_root=Path('outputs/tenstorrent/fusion_compile')
    norms={(rows,128):tuple(NativeProgram(program_root/f'bf16_rms_{name}_{rows}_128.json') for name in ['forward','backward']) for rows in [128,256]}
    sums={(rows,128):NativeProgram(program_root/f'bf16_column_sum_{rows}_128.json') for rows in [128,256]}
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'cases':[],
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
             [Path('tenstorrent/projected_attention.py'),Path('tenstorrent/resident_program.py'),
              *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json'
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic()
    context.open_device([1,1],[0])
    try:
        device=context.get_device()
        report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        programs={}; separate_programs={}
        evidence={}
        # A non-bank-aligned offset must select logical tiles, preserving guard tiles.
        cpu=[torch.randn(1,1,32,96).bfloat16() for _ in range(2)]+[torch.full((1,1,32,128),0.375).bfloat16()]
        expected=cpu[2].clone();expected[...,32:64]=cpu[0][...,32:64]+cpu[1][...,64:96]
        t=[ttnn.from_torch(p,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for p in cpu]
        dispatch_program(t,[[6,0,1,2,32,32,0,0,0,1,1,1,1,1,2,1]],programs)
        report['non_bank_aligned_offsets_and_guard_tiles_exact']=torch.equal(ttnn.to_torch(t[2]).view(torch.int16),expected.view(torch.int16))
        assert report['non_bank_aligned_offsets_and_guard_tiles_exact']
        seed=ttnn.from_torch(seed_cpu,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        for case in ['self','self_all_masked','cross_frozen','cross_trainable','cross_trainable_448']:
            cross=case.startswith('cross')
            values=cross_cpu if cross else self_cpu
            if case=='cross_trainable_448':
                values=[*cross_cpu[:4],torch.randn(1,4,448,128).bfloat16(),torch.randn(1,4,448,128).bfloat16()]
            inputs=[ttml.autograd.Tensor.from_numpy(p.float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for p in values]
            requires=[not(cross and i>=4 and case=='cross_frozen') for i in range(len(inputs))]
            for p,needed in zip(inputs,requires):p.set_requires_grad(needed)
            length=values[4].shape[-2] if cross else 32
            valid=433 if length==448 else 404 if cross else 28
            mask_cpu=(torch.arange(length)<valid).reshape(1,1,1,length).expand(1,1,32,length).float().contiguous()
            if case=='self_all_masked':mask_cpu.zero_()
            if case.startswith('cross_trainable'):mask_cpu[:,:,0].zero_();mask_cpu[:,:,1,20:]=0
            mask=ttml.autograd.Tensor.from_numpy(mask_cpu.numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            baseline=separate_attention(inputs,mask,norms,sums,separate_programs,cross)
            baseline.set_grad(seed);baseline.backward(False)
            expected=[torch.from_numpy(baseline.to_numpy(ttnn.float32)),
                      *[ttnn.to_torch(p.get_grad()).float() for p,needed in zip(inputs,requires) if needed]]
            native=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in inputs]
            context.reset_graph()
            actual_inputs=[ttml.autograd.create_tensor(p,needed) for p,needed in zip(native,requires)]
            operator=ProjectedCrossAttention if cross else ProjectedSelfAttention
            report['stage']=case+' resident forward/backward'
            result.write_text(json.dumps(report,indent=2))
            out=operator.apply(*actual_inputs,mask,programs)
            out.set_grad(seed);out.backward(False)
            actual=[torch.from_numpy(out.to_numpy(ttnn.float32)),
                    *[ttnn.to_torch(p.get_grad()).float() for p,needed in zip(actual_inputs,requires) if needed]]
            exact=[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)) for a,b in zip(actual,expected)]
            errors=[{'max_abs':(a-b).abs().max().item(),'different':int((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum())} for a,b in zip(actual,expected)]
            report['cases'].append({'case':case,'output_and_requested_vjps_exact':exact,'errors':errors,
                'frozen_inputs_without_grad':all(not p.is_grad_initialized() for p,needed in zip(actual_inputs,requires) if not needed)})
            evidence[case]={'actual':actual,'expected':expected}
            torch.save(evidence,root/'evidence.pt')
            result.write_text(json.dumps(report,indent=2))
            assert all(exact) and report['cases'][-1]['frozen_inputs_without_grad'],report['cases'][-1]
            context.reset_graph()
            if case not in ['self','cross_frozen']:continue
            timings={}
            for implementation in ['separate','resident']:
                samples=[]
                for repeat in range(6):
                    for p,needed in zip(actual_inputs,requires):
                        if needed:p.set_grad(ttnn.zeros_like(p.get_value(ttml.autograd.PreferredPrecision.NATIVE)))
                    ttnn.synchronize_device(device);tick=time.monotonic()
                    if implementation=='separate':out=separate_attention(actual_inputs,mask,norms,sums,separate_programs,cross)
                    else:out=operator.apply(*actual_inputs,mask,programs)
                    ttnn.synchronize_device(device);fw=time.monotonic()-tick
                    out.set_grad(seed);tick=time.monotonic();out.backward(False)
                    ttnn.synchronize_device(device);bw=time.monotonic()-tick
                    context.reset_graph()
                    if repeat:samples.append({'forward_ms':fw*1000,'backward_ms':bw*1000})
                timings[implementation]={'samples':samples,'median':{key:statistics.median(s[key] for s in samples) for key in ['forward_ms','backward_ms']}}
            report['cases'][-1]['timings']=timings
        report['programs_per_site']={'forward':1,'backward':1}
        report['phases']={'self_forward':10,'self_backward':22,'cross_forward':7,'cross_frozen_backward':11,'cross_trainable_backward':15}
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
