"""Single-program product: independent CPU checks and actual Qwen KV VJPs.

The real forward/dx/dw gates are unchanged. This qualifies a bounded experiment,
not a production backend or complete-model training speedup.
"""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
from tenstorrent.bilateral_matmul import matmul
from tenstorrent.staged_bilateral_matmul import matmul as staged_matmul
from tenstorrent.split_high_product import matmul as qualified_matmul
from tenstorrent.verify_split_matmul_device import error
from tenstorrent.verify_fusion_device import device_handles


def main(staged=False):
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');backend='staged_bilateral_matmul' if staged else 'bilateral_matmul'
    root=base/(backend+'_device');root.mkdir(exist_ok=True);product=staged_matmul if staged else matmul
    small_root=base/'bilateral_matmul_reference';reference=base/'split_matmul'
    assert json.loads((small_root/'result.json').read_text())['passed']
    assert json.loads((reference/'cpu_result.json').read_text())['passed']
    small=torch.load(small_root/'cpu.pt',weights_only=True)
    real=torch.load(reference/'cpu.pt',weights_only=True,mmap=True)
    if staged:
        large_root=base/'staged_block_reference'
        assert json.loads((large_root/'result.json').read_text())['passed']
        small += torch.load(large_root/'cpu.pt',weights_only=True,mmap=True)
    paths=[Path(__file__),Path('tenstorrent')/(backend+'.py'),Path('tenstorrent/split_high_product.py'),Path('tenstorrent/split_matmul.py'),
        *sorted((Path('tenstorrent/kernels')/backend).glob('*.cpp')),small_root/'cpu.pt',small_root/'result.json',reference/'cpu.pt',reference/'cpu_result.json',
        Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    if staged:paths += [large_root/'cpu.pt',large_root/'result.json']
    snapshots=root/'source';snapshots.mkdir(exist_ok=True)
    for path in paths[:7]:shutil.copy2(path,snapshots/path.name)
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
        'thresholds':{'forward_nrmse':1e-4,'gradient_nrmse':1e-3,'gradient_cosine':0.999999},
        'production_backend_changed':False,'full_model_qualification_claimed':False,'stage':'opening device',
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        for index,case in enumerate(small):
            values=[ttnn.from_torch(case[name].reshape(1,1,*case[name].shape),
                dtype=ttnn.float32 if case[name].dtype==torch.float32 else ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,device=device) for name in ['first','second']]
            report['stage']=f'small case {index}';result.write_text(json.dumps(report,indent=2))
            output=product(*values,case['transpose_first'],case['transpose_second'])
            record={'fixture':'CPU random','index':index,'input_shapes':[list(case[n].shape) for n in ['first','second']],
                'errors':error(ttnn.to_torch(output).reshape_as(case['output']),case['output'])}
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
            assert record['errors']['nrmse']<=1e-4,record
            for value in [output,*values]:ttnn.deallocate(value)
        for case in real:
            values=[]
            for name in ['input','weight','bias','dy']:
                value=case[name];shape=(1,1,1,value.numel()) if value.ndim==1 else (1,1,*value.shape)
                values.append(ttnn.from_torch(value.reshape(shape),dtype=ttnn.bfloat16 if value.dtype==torch.bfloat16 else ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,device=device))
            x,w,b,dy=values;record={'fixture':'independent original Qwen KV projection/VJPs','weight_dtype':case['stored_weight_dtype'],'errors':{}}
            report['cases'].append(record)
            for name,args,ta,tb in [('output',(x,w),False,True),('dx',(dy,w),False,False),('dw',(dy,x),True,False)]:
                report['stage']=f"{case['stored_weight_dtype']} {name}";result.write_text(json.dumps(report,indent=2))
                output=product(*args,ta,tb)
                if name=='output':
                    biased=ttnn.add(output,b);ttnn.deallocate(output);output=biased
                metrics=error(ttnn.to_torch(output).reshape_as(case[name]),case[name]);record['errors'][name]=metrics
                result.write_text(json.dumps(report,indent=2));print(name,metrics,flush=True)
                assert metrics['nrmse']<=(1e-4 if name=='output' else 1e-3) and (name=='output' or metrics['cosine']>=0.999999),record
                ttnn.deallocate(output)
            samples={'qualified':[],'fused':[]}
            for repeat in range(4):
                for backend in (['qualified','fused'] if repeat%2==0 else ['fused','qualified']):
                    ttnn.synchronize_device(device);begin=time.monotonic()
                    if backend=='fused':outputs=[product(x,w,False,True),product(dy,w),product(dy,x,True,False)]
                    else:outputs=[qualified_matmul(x,ttnn.transpose(w,-1,-2)),qualified_matmul(dy,w),qualified_matmul(ttnn.transpose(dy,-1,-2),x)]
                    ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                    if repeat:samples[backend].append(elapsed)
                    for value in outputs:ttnn.deallocate(value)
            record['warm_samples_seconds']=samples
            record['median_speedup']=sorted(samples['qualified'])[1]/sorted(samples['fused'])[1]
            result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
            for value in values:ttnn.deallocate(value)
        report.update(passed=True,stage='bounded product/VJP gates and matched warm timing complete')
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
