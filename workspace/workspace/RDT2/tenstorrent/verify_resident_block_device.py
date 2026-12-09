"""Complete block, condition/input/16 parameter adjoints and optional KV adjoints."""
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
from tenstorrent.modulated_ffn import ModulatedFFN
from tenstorrent.projected_attention import ProjectedSelfAttention,ProjectedCrossAttention
from tenstorrent.resident_block import ResidentBlock
from tenstorrent.resident_program import dispatch_program
from tenstorrent.sfpu_gated_residual import FusedGatedResidual
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.ttml_ops import PreciseSiLU,PreciseRMS,PreciseGain,PreciseShift,AddScalar,Chunk
from tenstorrent.verify_fusion_device import device_handles


def separate_block(inputs,self_mask,cross_mask,model,programs):
    x,c,k,v,*p=inputs
    mod=DirectLinear.apply(PreciseSiLU.apply(c,model.silu_programs),p[0],p[1],model.gain_programs)
    parts=Chunk.apply(mod,9)
    normalized=PreciseGain.apply(PreciseRMS.apply(x,model.norm_programs),p[2],model.gain_programs)
    normalized=PreciseShift.apply(PreciseGain.apply(normalized,AddScalar.apply(parts[1],1.0),model.gain_programs),parts[0],model.gain_programs)
    branch=ProjectedSelfAttention.apply(normalized,*p[3:8],self_mask,programs['attention'])
    x=FusedGatedResidual.apply(x,branch,parts[2],programs['residual'])
    normalized=PreciseGain.apply(PreciseRMS.apply(x,model.norm_programs),p[8],model.gain_programs)
    normalized=PreciseShift.apply(PreciseGain.apply(normalized,AddScalar.apply(parts[4],1.0),model.gain_programs),parts[3],model.gain_programs)
    branch=ProjectedCrossAttention.apply(normalized,*p[9:12],k,v,cross_mask,programs['attention'])
    x=FusedGatedResidual.apply(x,branch,parts[5],programs['residual'])
    return ModulatedFFN.apply(x,p[12],*parts[6:9],*p[13:16],programs['ffn'])


def main():
    torch.set_num_threads(4);torch.manual_seed(20261107)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/resident_block_device');root.mkdir(exist_ok=True)
    source=Path('outputs/tenstorrent/checkpoint')
    config=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    suffixes=['adaLN_modulation.1.weight','adaLN_modulation.1.bias','attn_norm.weight',
        'attn.wq.weight','attn.wkv.weight','attn.norm_q.weight','attn.norm_k.weight','attn.wo.weight',
        'cross_norm.weight','cross_attn.wq.weight','cross_attn.norm_q.weight','cross_attn.wo.weight',
        'ffn_norm.weight','ffn.w1.weight','ffn.w3.weight','ffn.w2.weight']
    cpu_x=torch.randn(1,1,32,1024).bfloat16();cpu_c=torch.randn(1,1,1,2048).bfloat16()
    cpu_seed=torch.randn_like(cpu_x)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [*[Path('tenstorrent')/n for n in ['resident_block.py','resident_program.py','projected_attention.py','modulated_ffn.py']],
             *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        model=TTMLFMExpert(config,weights)
        parameters=[model.parameters['model.blocks.0.'+name].get_value(ttml.autograd.PreferredPrecision.NATIVE) for name in suffixes]
        programs={};separate_programs={'attention':{},'residual':{},'ffn':{}}
        ones=ttnn.ones((1,1,32,2048),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        # A vector copy must clear padding while preserving neighboring output tiles.
        cpu=torch.randn(1,1,32,96).bfloat16();guard=torch.full((1,1,32,128),0.375).bfloat16()
        expected=guard.clone();expected[...,64:96]=0;expected[...,0,64:96]=cpu[...,0,32:64]
        a=ttnn.from_torch(cpu,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        b=ttnn.from_torch(guard,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        dispatch_program([a,b],[[13,0,0,1,32,32,0,0,0,1,1,1,2,1,0,2]],programs)
        report['logical_vector_padding_and_guard_tiles_exact']=torch.equal(ttnn.to_torch(b).view(torch.int16),expected.view(torch.int16))
        assert report['logical_vector_padding_and_guard_tiles_exact']
        seed=ttnn.from_torch(cpu_seed,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        evidence={}
        for case,length,train_kv in [('short_frozen',32,False),('real_length_frozen',416,False),('short_trainable',32,True)]:
            cpu_kv=[torch.randn(1,4,length,128).bfloat16() for _ in range(2)]
            native=[ttnn.from_torch(p,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for p in [cpu_x,cpu_c,*cpu_kv]]+parameters
            requires=[True,True,train_kv,train_kv]+[True]*16
            inputs=[ttml.autograd.create_tensor(p,needed) for p,needed in zip(native,requires)]
            self_mask=ttml.autograd.Tensor.from_numpy((torch.arange(32)<28).reshape(1,1,1,32).expand(1,1,32,32).float().contiguous().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            cm=(torch.arange(length)<(28 if length==32 else 404)).reshape(1,1,1,length).expand(1,1,32,length).float().contiguous()
            if train_kv:cm[:,:,0].zero_();cm[:,:,1,20:]=0
            cross_mask=ttml.autograd.Tensor.from_numpy(cm.numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            baseline=separate_block(inputs,self_mask,cross_mask,model,separate_programs)
            baseline.set_grad(seed);baseline.backward(False)
            expected=[torch.from_numpy(baseline.to_numpy(ttnn.float32)),*[ttnn.to_torch(p.get_grad()).float() for p,needed in zip(inputs,requires) if needed]]
            context.reset_graph()
            actual_inputs=[ttml.autograd.create_tensor(p,needed) for p,needed in zip(native,requires)]
            report['stage']=case+' resident forward/backward';result.write_text(json.dumps(report,indent=2))
            out=ResidentBlock.apply(*actual_inputs[:4],self_mask,cross_mask,*actual_inputs[4:],ones,programs)
            out.set_grad(seed);out.backward(False)
            actual=[torch.from_numpy(out.to_numpy(ttnn.float32)),*[ttnn.to_torch(p.get_grad()).float() for p,needed in zip(actual_inputs,requires) if needed]]
            padded=ttnn.empty_like(ones)
            dispatch_program([actual_inputs[1].get_grad(),ones,padded],
                [[9,0,1,2,32,2048,0,0,0,1,1,1,1]],programs)
            padding=ttnn.to_torch(padded)[...,1:,:].contiguous()
            clean_padding=torch.equal(padding.view(torch.int16),torch.zeros_like(padding).view(torch.int16))
            exact=[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)) for a,b in zip(actual,expected)]
            report['cases'].append({'case':case,'output_and_requested_vjps_exact':exact,'condition_gradient_padding_zero':clean_padding,
                'errors':[{'max_abs':(a-b).abs().max().item(),'different':int((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum())} for a,b in zip(actual,expected)]})
            evidence[case]={'actual':actual,'expected':expected};torch.save(evidence,root/'evidence.pt')
            result.write_text(json.dumps(report,indent=2));assert all(exact) and clean_padding,report['cases'][-1]
            context.reset_graph()
            if train_kv:continue
            timings={}
            for implementation in ['separate','resident']:
                samples=[]
                for repeat in range(6):
                    for p,needed in zip(actual_inputs,requires):
                        if needed:p.set_grad(ttnn.zeros_like(p.get_value(ttml.autograd.PreferredPrecision.NATIVE)))
                    ttnn.synchronize_device(device);tick=time.monotonic()
                    if implementation=='separate':out=separate_block(actual_inputs,self_mask,cross_mask,model,separate_programs)
                    else:out=ResidentBlock.apply(*actual_inputs[:4],self_mask,cross_mask,*actual_inputs[4:],ones,programs)
                    ttnn.synchronize_device(device);fw=time.monotonic()-tick
                    out.set_grad(seed);tick=time.monotonic();out.backward(False)
                    ttnn.synchronize_device(device);bw=time.monotonic()-tick
                    context.reset_graph()
                    if repeat:samples.append({'forward_ms':fw*1000,'backward_ms':bw*1000})
                timings[implementation]={'samples':samples,'median':{k:statistics.median(s[k] for s in samples) for k in ['forward_ms','backward_ms']}}
            report['cases'][-1]['timings']=timings
        report['programs']={'forward':1,'backward':1};report['phases']={'forward':55,'frozen_backward':81,'trainable_kv_backward':85}
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
