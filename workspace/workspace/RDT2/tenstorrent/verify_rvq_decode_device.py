"""Original FP32 RVQ on PCI 5: learned decoding, ID mapping and physical actions."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
from safetensors.torch import load_file
from tenstorrent.rvq_decode import NativeRVQDecoder
from tenstorrent.verify_fusion_device import device_handles


def metrics(actual,expected):
    a,b=actual.double().reshape(-1),expected.double().reshape(-1)
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),'max_abs':float((a-b).abs().max())}


def main():
    torch.set_num_threads(4)
    source=Path('/data/s2/minseok/rdt2-assets/rvq')
    reference=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_decode_reference')
    fixture=torch.load(reference/'evidence.pt',weights_only=True)
    weights=load_file(str(source/'model.safetensors'),device='cpu')
    root=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_decode_device');root.mkdir(exist_ok=True)
    files=[Path(__file__),Path('tenstorrent/rvq_decode.py'),Path('tenstorrent/sfpu_linear.py'),
           *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,
        'thresholds':{'nrmse':2e-4,'atol':2e-4,'rtol':2e-4},'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'cpu_reference_sha256':hashlib.sha256((reference/'result.json').read_bytes()).hexdigest(),
        'stage':'opening device'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    evidence=[]
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        model=NativeRVQDecoder(fixture['config'],weights,fixture['scale'],fixture['offset'],device)
        report['decoder_parameter_values']=model.parameter_count
        report['native_weight_dtype']='FP32'
        for index,case in enumerate(fixture['cases']):
            report['stage']='decoding '+case['name'];result.write_text(json.dumps(report,indent=2))
            language_ids=ttnn.from_torch(case['language_ids'].reshape(1,1,1,27).to(torch.uint32),
                dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            actions,normalized,tokens=model.from_language_ids(language_ids)
            observed=ttnn.to_torch(normalized).reshape(1,24,20)
            physical=ttnn.to_torch(actions).reshape(1,24,20)
            actual_ids=ttnn.to_torch(tokens).reshape(1,27).long()
            record={'name':case['name'],'token_mapping_exact':torch.equal(actual_ids,case['ids']),
                'normalized':metrics(observed,case['normalized']),'physical_actions':metrics(physical,case['actions'])}
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
            assert record['token_mapping_exact'] and bool(torch.isfinite(observed).all() and torch.isfinite(physical).all())
            for a,b in [(observed,case['normalized']),(physical,case['actions'])]:
                torch.testing.assert_close(a,b,atol=2e-4,rtol=2e-4)
                assert metrics(a,b)['nrmse']<=2e-4
            if index==0:
                assert set(model.trace)==set(fixture['trace']),(set(model.trace)-set(fixture['trace']),set(fixture['trace'])-set(model.trace))
                record['taps']={}
                for name,expected in fixture['trace'].items():
                    actual=ttnn.to_torch(model.trace[name]);record['taps'][name]=metrics(actual,expected)
                    result.write_text(json.dumps(report,indent=2))
                    torch.testing.assert_close(actual,expected,atol=2e-4,rtol=2e-4)
                    assert record['taps'][name]['nrmse']<=2e-4,name
            evidence.append({'name':case['name'],'normalized':observed,'actions':physical,'tokens':actual_ids})
        torch.save(evidence,root/'evidence.pt')
        report.update(passed=True,stage='all original decoder, mapping and action gates passed',cases_passed=len(evidence))
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
