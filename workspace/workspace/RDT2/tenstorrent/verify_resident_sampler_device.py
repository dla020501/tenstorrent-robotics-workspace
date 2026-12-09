"""Complete five-step native sampler against the pinned staged expert."""
import hashlib
import importlib.util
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
from tenstorrent.resident_program import dispatch_program
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture,device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261108)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/resident_sampler_device');root.mkdir(exist_ok=True)
    source=Path('outputs/tenstorrent/checkpoint')
    config=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    fixture=torch.load('outputs/tenstorrent/fm_device/cpu_evidence.pt',weights_only=True,map_location='cpu')
    reference=Path('/data/s2/minseok/rdt2-assets/evidence/resident_expert_device/pre_expert_reference/ttml_fm.py')
    spec=importlib.util.spec_from_file_location('pre_expert_fm',reference);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [reference,*[Path('tenstorrent')/n for n in ['ttml_fm.py','resident_expert.py','resident_block.py','resident_program.py']],
             *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        model=TTMLFMExpert(config,weights)
        # Check the scalar product/rounding before composing all five updates.
        values=ttnn.from_torch(torch.randn(1,1,32,32).bfloat16(),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        expected=ttnn.multiply(values,0.2,fast_and_approximate_mode=False);out=ttnn.empty_like(values)
        dispatch_program([values,model.sampling_step,out],[[14,0,1,2,32,32,0,0,0,1,1,1,1]],{})
        exact=torch.equal(ttnn.to_torch(out).view(torch.int16),ttnn.to_torch(expected).view(torch.int16))
        report['scalar_euler_product_exact']=exact;report['step_dtype']=str(model.sampling_step.dtype)
        result.write_text(json.dumps(report,indent=2));assert exact
        baseline=module.TTMLFMExpert.__new__(module.TTMLFMExpert);baseline.__dict__=model.__dict__.copy()
        inputs,timestep,cache,mask=make_native_fixture(fixture,config,device,model.padded_tokens)
        expected=torch.from_numpy(baseline.predict_action(inputs[0],inputs[2],cache,mask).to_numpy(ttnn.float32))
        report['stage']='one complete sampler dispatch';result.write_text(json.dumps(report,indent=2))
        actual=torch.from_numpy(model.predict_action(inputs[0],inputs[2],cache,mask).to_numpy(ttnn.float32))
        report['actions_bitwise_exact']=torch.equal(actual.contiguous().view(torch.int32),expected.contiguous().view(torch.int32))
        report['max_abs']=(actual-expected).abs().max().item()
        torch.save({'actual':actual,'expected':expected},root/'evidence.pt')
        result.write_text(json.dumps(report,indent=2));assert report['actions_bitwise_exact']
        report['arithmetic_programs_per_request']=1;report['phases']=4226
        samples={'separate':[],'resident':[]}
        for repeat in range(6):
            for name,selected in ([('separate',baseline),('resident',model)] if repeat%2==0 else [('resident',model),('separate',baseline)]):
                context.reset_graph();ttnn.synchronize_device(device);tick=time.monotonic()
                action=selected.predict_action(inputs[0],inputs[2],cache,mask)
                ttnn.synchronize_device(device);elapsed=1000*(time.monotonic()-tick)
                observed=torch.from_numpy(action.to_numpy(ttnn.float32))
                assert torch.equal(observed.contiguous().view(torch.int32),expected.contiguous().view(torch.int32))
                if repeat:samples[name].append(elapsed)
        report['samples_ms']=samples;report['median_ms']={name:statistics.median(values) for name,values in samples.items()}
        report['timing_scope']='Synthetic 16 valid KV padded to 32; cached weights, five alternating warmed synchronized samples, host scheduling included; model construction excluded'
        held=model.predict_action(inputs[0],inputs[2],cache,mask)
        held_expected=torch.from_numpy(held.to_numpy(ttnn.float32)).clone()
        parameter=model.parameters['model.final_layer.ffn.fc2.bias']
        original=parameter.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        parameter.set_value(ttnn.add(original,0.0625,fast_and_approximate_mode=False))
        changed_noise=ttml.autograd.create_tensor(ttnn.add(inputs[2].get_value(ttml.autograd.PreferredPrecision.NATIVE),0.125,
            fast_and_approximate_mode=False),False)
        changed=torch.from_numpy(model.predict_action(inputs[0],changed_noise,cache,mask).to_numpy(ttnn.float32))
        changed_expected=torch.from_numpy(baseline.predict_action(inputs[0],changed_noise,cache,mask).to_numpy(ttnn.float32))
        report['new_input_and_live_weight_rebinding_exact']=torch.equal(changed.contiguous().view(torch.int32),changed_expected.contiguous().view(torch.int32))
        report['changed_request_changes_output']=not torch.equal(changed.contiguous().view(torch.int32),expected.contiguous().view(torch.int32))
        preserved=torch.from_numpy(held.to_numpy(ttnn.float32))
        report['previous_output_preserved']=torch.equal(preserved.contiguous().view(torch.int32),held_expected.contiguous().view(torch.int32))
        parameter.set_value(original)
        # A diagnostic intermediate can become the next request's input.
        scratch_noise=model.trace['prediction']
        alias_expected=torch.from_numpy(baseline.predict_action(inputs[0],scratch_noise,cache,mask).to_numpy(ttnn.float32))
        alias_actual=torch.from_numpy(model.predict_action(inputs[0],scratch_noise,cache,mask).to_numpy(ttnn.float32))
        report['scratch_alias_input_exact']=torch.equal(alias_actual.contiguous().view(torch.int32),alias_expected.contiguous().view(torch.int32))
        queued_expected=[torch.from_numpy(baseline.predict_action(inputs[0],noise,cache,mask).to_numpy(ttnn.float32))
                         for noise in [inputs[2],changed_noise]]
        queued=[model.predict_action(inputs[0],noise,cache,mask) for noise in [inputs[2],changed_noise]]
        report['queued_requests_exact']=all(torch.equal(torch.from_numpy(value.to_numpy(ttnn.float32)).contiguous().view(torch.int32),
            expected_value.contiguous().view(torch.int32)) for value,expected_value in zip(queued,queued_expected))
        assert all(report[k] for k in ['new_input_and_live_weight_rebinding_exact','changed_request_changes_output','previous_output_preserved','scratch_alias_input_exact','queued_requests_exact'])
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
