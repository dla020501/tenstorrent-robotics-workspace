"""Independent complete-policy gates and matched timing for frozen TTNN attention."""
import hashlib
import io
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import ttnn
import ttml
from PIL import Image
from tenstorrent.fm_policy import NativeFMPolicy
from experiments.rdt2_sim.frozen_matrix_core import MatrixCoreFrozenVision as BaselineVision
from experiments.rdt2_sim.frozen_matrix_core import MatrixCoreFrozenLanguage as BaselineLanguage
from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision,MatrixCoreAttentionLanguage
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    cpu=json.loads((root/'pretrained_cpu_reference.json').read_text());assert cpu['completed']
    reference=torch.load(root/'pretrained_cpu_reference.pt',weights_only=True)
    image=Image.open(cpu['image_path']).convert('RGB');instruction='Lift the pot with both hands.'
    real_root=root.parent/'fm_policy_reference'
    real_reference=torch.load(real_root/'evidence.pt',weights_only=True)
    fixtures=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)['samples']
    fixture=next(c for c in fixtures if c['key']==real_reference['sample_key'])
    real_image=Image.open(io.BytesIO(fixture['image_jpeg'])).convert('RGB')
    cases=[{'name':'sim_initial','image':image,'instruction':instruction,'state':torch.zeros(20),**reference},
        *[{'name':c['name'],'image':real_image,'instruction':fixture['instruction'],**c} for c in real_reference['cases']]]
    paths=[Path(__file__),Path('experiments/rdt2_sim/frozen_matrix_core.py'),Path('experiments/rdt2_sim/frozen_attention.py'),*Path('tenstorrent').glob('*.py'),*Path('tenstorrent/kernels').rglob('*.cpp'),*Path('tenstorrent/kernels').rglob('*.hpp')]
    report={'passed':False,'pid':os.getpid(),'stage':'opening PCI5','source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'samples':{'matrix_only':[],'matrix_and_attention':[]},'original_cpu_gate':.03,'watcher_enabled':False,'case_errors':[],
        'scope':__doc__,'production_defaults_changed':False,'baseline':'qualified BF16 matrix-core linears; original SFPU attention'}
    result=root/'frozen_attention_validation.json';result.write_text(json.dumps(report,indent=2)+'\n')
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();policy=NativeFMPolicy(device)
        for repeat in range(4):
            for name in (['matrix_only','matrix_and_attention'] if repeat%2==0 else ['matrix_and_attention','matrix_only']):
                policy.conditioner.vision.__class__=BaselineVision if name=='matrix_only' else MatrixCoreAttentionVision
                policy.conditioner.language.__class__=BaselineLanguage if name=='matrix_only' else MatrixCoreAttentionLanguage
                report['stage']=f'{name} repeat{repeat}';result.write_text(json.dumps(report,indent=2)+'\n')
                context.reset_graph();ttnn.synchronize_device(device);start=time.monotonic()
                output=policy.predict(image,instruction,torch.zeros(20),reference['noise'])
                ttnn.synchronize_device(device);seconds=time.monotonic()-start
                if repeat:report['samples'][name].append(seconds)
                actual=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20).double();expected=reference['normalized'].double()
                error=float((actual-expected).norm()/expected.norm().clamp_min(1e-30))
                report[name+'_normalized_nrmse']=error;report[name+'_max_abs']=float((actual-expected).abs().max())
                torch.testing.assert_close(actual,expected,atol=.04,rtol=.04);assert error<=.03
                if repeat==0:
                    report['case_errors'].append({'backend':name,'case':'sim_initial','nrmse':error})
                    for case in cases[1:]:
                        output=policy.predict(case['image'],case['instruction'],case['state'],case['noise'])
                        actual=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20).double();expected=case['normalized'].double()
                        error=float((actual-expected).norm()/expected.norm().clamp_min(1e-30))
                        report['case_errors'].append({'backend':name,'case':case['name'],'nrmse':error})
                        result.write_text(json.dumps(report,indent=2)+'\n')
                        torch.testing.assert_close(actual,expected,atol=.04,rtol=.04);assert error<=.03
                result.write_text(json.dumps(report,indent=2)+'\n')
        report['median_seconds']={n:sorted(v)[1] for n,v in report['samples'].items()}
        report['speedup']=report['median_seconds']['matrix_only']/report['median_seconds']['matrix_and_attention']
        report['all_declared_sources_unchanged']=all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in report['source_sha256'].items())
        assert report['all_declared_sources_unchanged']
        report.update(passed=True,stage='independent CPU full-policy gates and matched timing passed')
    finally:
        context.reset_graph();ttml.close_device_mesh();result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
