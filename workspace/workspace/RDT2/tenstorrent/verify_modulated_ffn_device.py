"""Bounded resident modulated FFN forward/eight-VJP qualification on PCI 5."""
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
from tenstorrent.native_program import NativeProgram
from tenstorrent.persistent_ffn import PersistentFFN
from tenstorrent.resident_program import dispatch_program
from tenstorrent.sfpu_gated_residual import FusedGatedResidual
from tenstorrent.ttml_ops import AddScalar,PreciseGain,PreciseRMS,PreciseShift
from tenstorrent.verify_fusion_device import device_handles


def separate_modulated_ffn(inputs,norms,sums,programs):
    x,weight,shift,scale,gate,w1,w3,w2=inputs
    norm=PreciseRMS.apply(x,norms)
    gained=PreciseGain.apply(norm,weight,sums)
    scaled=PreciseGain.apply(gained,AddScalar.apply(scale,1.0),sums)
    modulated=PreciseShift.apply(scaled,shift,sums)
    branch=PersistentFFN.apply(modulated,w1,w3,w2,programs['ffn'])
    return FusedGatedResidual.apply(x,branch,gate,programs['residual'])


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/modulated_ffn_device')
    root.mkdir(exist_ok=True)
    checkpoint=Path('outputs/tenstorrent/checkpoint')
    weights=torch.load((checkpoint/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    cpu=[torch.randn(1,1,32,1024).bfloat16(),
         weights['model.blocks.0.ffn_norm.weight'].reshape(1,1,1,1024).bfloat16(),
         *[(0.1*torch.randn(1,1,1,1024)).bfloat16() for _ in range(3)],
         *[weights['model.blocks.0.ffn.'+name+'.weight'].reshape(1,1,*weights['model.blocks.0.ffn.'+name+'.weight'].shape).bfloat16()
           for name in ['w1','w3','w2']]]
    seed_cpu=torch.randn_like(cpu[0])
    program_root=Path('outputs/tenstorrent/fusion_compile')
    norms={(32,1024):tuple(NativeProgram(program_root/f'bf16_rms_{name}_32_1024.json') for name in ['forward','backward'])}
    sums={(32,1024):NativeProgram(program_root/'bf16_column_sum_32_1024.json')}
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
            'cases':[],'primitive_checks':{},'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path('tenstorrent/modulated_ffn.py'),Path('tenstorrent/resident_program.py'),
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
        programs={}
        separate_programs={'ffn':{},'residual':{}}
        seed=ttnn.from_torch(seed_cpu,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        evidence={}
        for case in ['checkpoint_random','zero_input','zero_gate_and_scale_minus_one']:
            values=[p.clone() for p in cpu]
            if case=='zero_input':values[0].zero_()
            if case=='zero_gate_and_scale_minus_one':values[3].fill_(-1);values[4].zero_()
            inputs=[ttml.autograd.Tensor.from_numpy(p.float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for p in values]
            for p in inputs:p.set_requires_grad(True)
            baseline=separate_modulated_ffn(inputs,norms,sums,separate_programs)
            baseline.set_grad(seed);baseline.backward(False)
            expected=[torch.from_numpy(baseline.to_numpy(ttnn.float32)),*[ttnn.to_torch(p.get_grad()).float() for p in inputs]]
            native=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in inputs]
            if case=='checkpoint_random':
                # Check the new normalization opcodes independently before the composition.
                norm_out=ttnn.empty_like(native[0]);norm_dx=ttnn.empty_like(native[0])
                dispatch_program([native[0],seed,norm_out,norm_dx],
                    [[7,0,0,2,32,1024,0,0,0,1,1,1,2],
                     [8,0,1,3,32,1024,0,0,0,1,1,1,2]],programs)
                isolated=ttml.autograd.create_tensor(native[0],True)
                reference=PreciseRMS.apply(isolated,norms)
                reference.set_grad(seed);reference.backward(False)
                primitive_expected=[torch.from_numpy(reference.to_numpy(ttnn.float32)),ttnn.to_torch(isolated.get_grad()).float()]
                primitive_actual=[ttnn.to_torch(p).float() for p in [norm_out,norm_dx]]
                report['primitive_checks']['rms_forward_backward_exact']=[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)) for a,b in zip(primitive_actual,primitive_expected)]
                evidence['rms']={'actual':primitive_actual,'expected':primitive_expected}
                torch.save(evidence,root/'evidence.pt')
                result.write_text(json.dumps(report,indent=2))
                assert all(report['primitive_checks']['rms_forward_backward_exact'])
            context.reset_graph()
            actual_inputs=[ttml.autograd.create_tensor(p,True) for p in native]
            report['stage']=case+' resident forward/backward'
            result.write_text(json.dumps(report,indent=2))
            actual_output=ModulatedFFN.apply(*actual_inputs,programs)
            actual_output.set_grad(seed);actual_output.backward(False)
            actual=[torch.from_numpy(actual_output.to_numpy(ttnn.float32)),*[ttnn.to_torch(p.get_grad()).float() for p in actual_inputs]]
            exact=[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)) for a,b in zip(actual,expected)]
            errors=[{'max_abs':(a-b).abs().max().item(),'different':int((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum())} for a,b in zip(actual,expected)]
            report['cases'].append({'case':case,'output_and_eight_vjps_exact':exact,'errors':errors})
            evidence[case]={'actual':actual,'expected':expected}
            torch.save(evidence,root/'evidence.pt')
            result.write_text(json.dumps(report,indent=2))
            assert all(exact),report['cases'][-1]
            context.reset_graph()
        actual_inputs=[ttml.autograd.Tensor.from_numpy(p.float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for p in cpu]
        for p in actual_inputs:p.set_requires_grad(True)
        timings={}
        for implementation in ['separate','resident']:
            samples=[]
            for repeat in range(6):
                for p in actual_inputs:p.set_grad(ttnn.zeros_like(p.get_value(ttml.autograd.PreferredPrecision.NATIVE)))
                ttnn.synchronize_device(device)
                tick=time.monotonic()
                if implementation=='separate':out=separate_modulated_ffn(actual_inputs,norms,sums,separate_programs)
                else:out=ModulatedFFN.apply(*actual_inputs,programs)
                ttnn.synchronize_device(device)
                forward=time.monotonic()-tick
                out.set_grad(seed)
                tick=time.monotonic()
                out.backward(False)
                ttnn.synchronize_device(device)
                backward=time.monotonic()-tick
                context.reset_graph()
                if repeat:samples.append({'forward_ms':forward*1000,'backward_ms':backward*1000})
            timings[implementation]={'samples':samples,'median':{key:statistics.median(p[key] for p in samples)
                for key in ['forward_ms','backward_ms']}}
        report['warmed_synchronized_timings']=timings
        report['timing_scope']='Complete modulated FFN segment, host dispatch/autograd included, five warmed samples; not full-model throughput'
        report['programs']={'forward':1,'backward':1}
        report['phases']={'forward':11,'backward':20}
        report['passed']=True
        report['stage']='complete'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
