"""Bounded matrix-core FP32 approximation: local VJPs and warm timings on PCI 5."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.split_matmul import matmul
from tenstorrent.sfpu_linear import linear
from tenstorrent.verify_fusion_device import device_handles


def projection(mode,x,weight,bias,dy):
    if mode=='matrix_cores':
        y=ttnn.add(matmul(x,ttnn.transpose(weight,-1,-2)),bias)
        dx=matmul(dy,weight)
        dw=matmul(ttnn.transpose(dy,-1,-2),x)
    else:
        weight=ttnn.typecast(weight,ttnn.float32)
        y=linear(x,weight,bias)
        dx=linear(dy,ttnn.transpose(weight,-1,-2))
        dw=linear(ttnn.transpose(dy,-1,-2),ttnn.transpose(x,-1,-2))
    return {'output':y,'dx':dx,'dw':dw}


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/split_matmul')
    reference=json.loads((root/'cpu_result.json').read_text());assert reference['passed']
    cases=torch.load(root/'cpu.pt',weights_only=True,mmap=True)
    files=[Path(__file__),Path('tenstorrent/split_matmul.py'),Path('tenstorrent/sfpu_linear.py'),
        *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp')),root/'cpu_result.json',
        Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'cases':[],
        'thresholds':{'forward_nrmse':0.0001,'gradient_nrmse':0.001,'gradient_cosine':0.999999},
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files},
        'production_backend_changed':False,'full_model_qualification_claimed':False,
        'timing_scope':'Three warmed synchronized samples of forward, dx and dw, including host dispatch and splitting.'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        for index,case in enumerate(cases):
            tensors=[]
            for name in ['input','weight','bias','dy']:
                value=case[name];shape=(1,1,1,value.numel()) if value.ndim==1 else (1,1,*value.shape)
                dtype=ttnn.bfloat16 if value.dtype==torch.bfloat16 else ttnn.float32
                tensors.append(ttnn.from_torch(value.reshape(shape),dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device))
            record={'stored_weight_dtype':case['stored_weight_dtype'],'modes':{}};report['cases'].append(record)
            for mode in ['sfpu','matrix_cores']:
                report['stage']=f'case {index} {mode} numerical gates';result.write_text(json.dumps(report,indent=2))
                outputs=projection(mode,*tensors)
                metrics={name:error(ttnn.to_torch(value).reshape_as(case[name]),case[name]) for name,value in outputs.items()}
                record['modes'][mode]={'errors':metrics}
                assert metrics['output']['nrmse']<=0.0001 and all(metrics[name]['nrmse']<=0.001 and
                    metrics[name]['cosine']>=0.999999 for name in ['dx','dw']),metrics
                del outputs
            for mode in ['sfpu','matrix_cores']:
                samples=[]
                for _ in range(3):
                    ttnn.synchronize_device(device);begin=time.monotonic()
                    outputs=projection(mode,*tensors);ttnn.synchronize_device(device)
                    samples.append(time.monotonic()-begin);del outputs
                record['modes'][mode]['warm_seconds']=samples
            record['median_speedup']=sorted(record['modes']['sfpu']['warm_seconds'])[1]/sorted(record['modes']['matrix_cores']['warm_seconds'])[1]
            print(record,flush=True);result.write_text(json.dumps(report,indent=2))
        report['passed']=True;report['stage']='local numerical gates and bounded timings complete'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed']


if __name__=='__main__':main()
