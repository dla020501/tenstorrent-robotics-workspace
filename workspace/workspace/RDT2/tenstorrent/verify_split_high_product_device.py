"""Bounded high-product decomposition versus independent original local VJPs."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.split_high_product import matmul
from tenstorrent.verify_split_matmul_device import error
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');reference=base/'split_matmul'
    data=torch.load(reference/'cpu.pt',weights_only=True,mmap=True)
    root=base/'split_high_product_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/split_high_product.py'),Path('tenstorrent/split_matmul.py'),
           reference/'cpu.pt',Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
            'thresholds':{'forward_nrmse':0.0001,'gradient_nrmse':0.001,'gradient_cosine':0.999999},
            'production_backend_changed':False,'full_model_qualification_claimed':False,
            'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        for case in data:
            tensors=[]
            for name in ['input','weight','bias','dy']:
                v=case[name];shape=(1,1,1,v.numel()) if v.ndim==1 else (1,1,*v.shape)
                tensors.append(ttnn.from_torch(v.reshape(shape),dtype=ttnn.bfloat16 if v.dtype==torch.bfloat16 else ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,device=device))
            x,w,b,dy=tensors
            outputs={'output':ttnn.add(matmul(x,ttnn.transpose(w,-1,-2)),b),
                     'dx':matmul(dy,w),'dw':matmul(ttnn.transpose(dy,-1,-2),x)}
            metrics={name:error(ttnn.to_torch(value).reshape_as(case[name]),case[name]) for name,value in outputs.items()}
            record={'weight_dtype':case['stored_weight_dtype'],'errors':metrics}
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
            assert metrics['output']['nrmse']<=0.0001 and all(metrics[name]['nrmse']<=0.001 and
                metrics[name]['cosine']>=0.999999 for name in ['dx','dw']),record
            for tensor in [*outputs.values(),*tensors]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='independent local gates pass; no whole-model qualification'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
