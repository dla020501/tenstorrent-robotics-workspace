"""Whole FM forward/loss/backward A/B; shared weights, no optimizer or I/O in timing."""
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
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture,device_handles


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_timing')
    root.mkdir(exist_ok=True)
    source=Path('outputs/tenstorrent/checkpoint')
    config=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    fixture=torch.load('outputs/tenstorrent/fm_device/cpu_evidence.pt',weights_only=True,map_location='cpu')
    golden=torch.load('outputs/tenstorrent/fm_device/direct_sfpu_attention/device_evidence.pt',weights_only=True,mmap=True,map_location='cpu')
    reference=Path('/data/s2/minseok/rdt2-assets/evidence/resident_expert_device/pre_expert_reference/ttml_fm.py')
    spec=importlib.util.spec_from_file_location('pre_projection_fm',reference)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
        'baseline_source_sha256':{str(reference):hashlib.sha256(reference.read_bytes()).hexdigest()},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [*[Path('tenstorrent')/n for n in ['ttml_fm.py','ttml_ops.py','ttml_linear.py',
                'resident_expert.py','resident_block.py','projected_attention.py','modulated_ffn.py','persistent_attention.py','resident_program.py']],
             *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]},
        'samples':{'separate':[],'resident':[]},'all_losses_and_predictions_exact':True}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        model=TTMLFMExpert(config,weights)
        # Reuse the identical live parameters/constants with the pinned earlier methods.
        baseline=module.TTMLFMExpert.__new__(module.TTMLFMExpert)
        baseline.__dict__=model.__dict__.copy()
        models={'separate':baseline,'resident':model}
        # zero_grad clears native gradients through the SDK; no optimizer step is run.
        optimizer=ttml.optimizers.AdamWFullPrecision(model.parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-5,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        inputs,timestep,cache,mask=make_native_fixture(fixture,config,device,model.padded_tokens)
        for repeat in range(6):
            for name in (['separate','resident'] if repeat%2==0 else ['resident','separate']):
                selected=models[name]
                optimizer.zero_grad()
                context.reset_graph();ttnn.synchronize_device(device)
                report['stage']=f'{name} sample {repeat}'
                result.write_text(json.dumps(report,indent=2))
                tick=time.monotonic();loss=selected.loss(*inputs,timestep,cache,mask)
                ttnn.synchronize_device(device);forward=time.monotonic()-tick
                tick=time.monotonic();loss.backward(False)
                ttnn.synchronize_device(device);backward=time.monotonic()-tick
                actual_loss=torch.from_numpy(loss.to_numpy(ttnn.float32)).reshape(())
                prediction=torch.from_numpy(selected.trace['prediction'].to_numpy(ttnn.float32)).reshape_as(golden['actual_forward'])
                assert torch.equal(actual_loss.view(torch.int32),golden['actual_loss'].view(torch.int32))
                assert torch.equal(prediction.contiguous().view(torch.int32),golden['actual_forward'].contiguous().view(torch.int32))
                context.reset_graph()
                if repeat:report['samples'][name].append({'forward_ms':forward*1000,'backward_ms':backward*1000})
                if repeat==5:
                    signatures={}
                    for parameter,value in selected.parameters.items():
                        if not value.is_grad_initialized():continue
                        cpu=ttnn.to_torch(value.get_grad()).float().contiguous()
                        signatures[parameter]=hashlib.sha256(cpu.numpy().tobytes()).hexdigest()
                    report[name+'_gradient_sha256']=signatures
                result.write_text(json.dumps(report,indent=2))
        assert len(report['separate_gradient_sha256'])==250
        assert report['separate_gradient_sha256']==report['resident_gradient_sha256']
        report['all_250_gradients_exact_between_paths']=True
        report['median']={name:{key:statistics.median(s[key] for s in samples) for key in ['forward_ms','backward_ms']}
                          for name,samples in report['samples'].items()}
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('gradient_sha256')},indent=2))


if __name__=='__main__':main()
