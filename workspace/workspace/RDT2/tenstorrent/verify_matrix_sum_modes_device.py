"""Bounded signed/partial dot diagnostics on retained native high operands."""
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
from tenstorrent.verify_split_matmul_device import error


def main():
    torch.set_num_threads(4);torch.manual_seed(29)
    base=Path('/data/s2/minseok/rdt2-assets/evidence')
    source=base/'split_accumulation_device/dx_k32.pt'
    saved=torch.load(source,weights_only=True,mmap=True)
    root=base/'matrix_sum_modes_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),source,Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
            'production_backend_changed':False,'full_model_qualification_claimed':False,
            'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    fixtures=[('actual_dx',saved['high_a'][:128,:32].contiguous(),saved['high_b'][:32,:128].contiguous()),
              ('random',torch.randn(128,32).bfloat16().float(),torch.randn(32,128).bfloat16().float())]
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
        for name,a,b in fixtures:
            expected=(a.double()@b.double()).float()
            record={'name':name,'group_cases':[]}
            for group in [32,16,8,4,2,1]:
                output=None
                for offset in range(0,32,group):
                    left=torch.zeros_like(a);right=torch.zeros_like(b)
                    left[:,offset:offset+group]=a[:,offset:offset+group]
                    right[offset:offset+group]=b[offset:offset+group]
                    x,w=[ttnn.from_torch(v.reshape(1,1,*v.shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for v in [left,right]]
                    part=ttnn.matmul(x,w,dtype=ttnn.float32,compute_kernel_config=config)
                    output=part if output is None else ttnn.add(output,part)
                    ttnn.deallocate(x);ttnn.deallocate(w)
                actual=ttnn.to_torch(output).reshape(128,128)
                metric={'nonzero_k_per_matmul':group,'error_to_fp64_product':error(actual,expected)}
                record['group_cases'].append(metric);print(name,metric,flush=True)
                ttnn.deallocate(output)
            output=None
            for a_sign in [1,-1]:
                for b_sign in [1,-1]:
                    left=(a*a_sign).clamp_min(0);right=(b*b_sign).clamp_min(0)
                    x,w=[ttnn.from_torch(v.reshape(1,1,*v.shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for v in [left,right]]
                    part=ttnn.matmul(x,w,dtype=ttnn.float32,compute_kernel_config=config)
                    if a_sign*b_sign<0:part=ttnn.neg(part)
                    output=part if output is None else ttnn.add(output,part)
                    ttnn.deallocate(x);ttnn.deallocate(w)
            actual=ttnn.to_torch(output).reshape(128,128)
            record['positive_products_error_to_fp64']=error(actual,expected)
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
            print(name,'positive_products',record['positive_products_error_to_fp64'],flush=True)
            ttnn.deallocate(output)
        report['passed']=True;report['stage']='diagnostics complete; model gates unchanged'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
