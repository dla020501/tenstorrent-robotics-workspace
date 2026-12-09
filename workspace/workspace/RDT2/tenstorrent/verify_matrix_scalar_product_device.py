"""Isolate matrix-engine multiplication with one nonzero contraction term."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matrix_scalar_product_device');root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
            'production_backend_changed':False,
            'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    values=(1+torch.arange(128).float()/128)
    expected=values[:,None]*values[None,:]
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    outputs={}
    try:
        assert device_handles()==[5]
        for position in [0,1,15,16,31]:
            x=torch.zeros(128,32);w=torch.zeros(32,128);x[:,position]=values;w[position]=values
            a,b=[ttnn.from_torch(v.reshape(1,1,*v.shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for v in [x,w]]
            for fidelity in [ttnn.MathFidelity.LoFi,ttnn.MathFidelity.HiFi2,ttnn.MathFidelity.HiFi3,ttnn.MathFidelity.HiFi4]:
                config=ttnn.WormholeComputeKernelConfig(math_fidelity=fidelity,math_approx_mode=False,
                    fp32_dest_acc_en=True,packer_l1_acc=False)
                output=ttnn.matmul(a,b,dtype=ttnn.float32,compute_kernel_config=config,core_grid=ttnn.CoreGrid(x=8,y=8))
                actual=ttnn.to_torch(output).reshape(128,128)
                equal=actual.view(torch.int32)==expected.view(torch.int32)
                difference=actual-expected
                record={'position':position,'fidelity':str(fidelity),'exact_values':int(equal.sum()),
                        'values':equal.numel(),'maximum_absolute_error':float(difference.abs().max()),
                        'mean_signed_error':float(difference.mean())}
                report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
                outputs[f'{position}_{fidelity}']=actual
                print(json.dumps(record),flush=True)
                ttnn.deallocate(output)
            ttnn.deallocate(a);ttnn.deallocate(b)
        torch.save({'expected':expected,'outputs':outputs},root/'evidence.pt')
        report['passed']=True;report['stage']='multiplication diagnostic completed'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
