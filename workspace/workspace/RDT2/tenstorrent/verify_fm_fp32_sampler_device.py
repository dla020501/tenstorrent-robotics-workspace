"""Five FP32 Euler steps in one resident program versus original CPU Math."""
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_fp32_device import fixture,error
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fm_fp32_resident')
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'forward_nrmse_limit':1e-4,
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path('tenstorrent/ttml_fm.py'),Path('tenstorrent/resident_expert.py'),
             Path('tenstorrent/verify_fm_fp32_device.py'),*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'sampler_result.json';result.write_text(json.dumps(report,indent=2))
    source=Path('outputs/tenstorrent/checkpoint');cfg=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        report['cases']=[]
        for dtype in [ttnn.bfloat16,ttnn.float32]:
            bf16=dtype==ttnn.bfloat16
            data=torch.load('outputs/tenstorrent/fm_device/cpu_evidence.pt' if bf16 else root/'cpu.pt',weights_only=True,mmap=True,map_location='cpu')
            reference=torch.load('outputs/tenstorrent/resident_sampler_device/evidence.pt',weights_only=True,map_location='cpu')['actual'] if bf16 else torch.load(root/'cpu_sampler.pt',weights_only=True,map_location='cpu')
            model=TTMLFMExpert(cfg,weights,dtype=dtype)
            leaves,time_value,cache,mask=fixture(data,cfg,device,dtype)
            output=model.predict_action(leaves[0],leaves[2],cache,mask)
            observed=torch.from_numpy(output.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape_as(reference)
            case={'dtype':str(dtype),'error':error(observed,reference),'phases':len(model.sampler_plans['schedule']['sequence'].phases),'arithmetic_programs':1}
            report['cases'].append(case)
            torch.save({'actual':observed,'expected':reference},root/('bf16_sampler.pt' if bf16 else 'sampler.pt'))
            assert case['phases']==4226 and not output.get_requires_grad()
            assert torch.equal(observed,reference) if bf16 else case['error']['nrmse']<=report['forward_nrmse_limit']
            context.reset_graph()
            del model,leaves,time_value,cache,mask,output,data
            gc.collect()
        report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
