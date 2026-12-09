"""Bounded matrix-engine accumulation attribution at real projection geometry.

High-component operands are read back only for diagnostic attribution. Neither
these diagnostic products nor this script replace an independent model gate.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.split_matmul import components
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.verify_split_matmul_device import error


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');reference=base/'split_matmul'
    case=torch.load(reference/'cpu.pt',weights_only=True,mmap=True)[0]
    root=base/'split_accumulation_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/split_matmul.py'),reference/'cpu.pt',
           Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
            'production_backend_changed':False,'cases':[],
            'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
        for name,raw,weight in [('forward',case['input'],case['weight'].T.contiguous()),
                                ('dx',case['dy'],case['weight'])]:
            m,k=raw.shape;n=weight.shape[-1]
            value=ttnn.from_torch(raw.reshape(1,1,m,k),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            parts=components(value);a=parts[0]
            b=ttnn.from_torch(weight.reshape(1,1,k,n),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
            actual_a=ttnn.to_torch(a).reshape(m,k).float()
            actual_b=ttnn.to_torch(b).reshape(k,n).float()
            expected=actual_a@actual_b
            record={'name':name,'shape':[m,k,n],
                    'high_component_differs_from_torch_rne':int((actual_a!=raw.bfloat16().float()).sum()),
                    'weight_readback_exact':torch.equal(actual_b,weight.float()),'chunks':[]}
            assert record['weight_readback_exact']
            for chunk in sorted(set([32,128,512,k])):
                report['stage']=f'{name}: K chunk {chunk}';result.write_text(json.dumps(report,indent=2))
                output=None
                for offset in range(0,k,chunk):
                    end=min(offset+chunk,k)
                    left=ttnn.slice(a,(0,0,0,offset),(1,1,m,end))
                    right=ttnn.slice(b,(0,0,offset,0),(1,1,end,n))
                    partial=ttnn.matmul(left,right,dtype=ttnn.float32,compute_kernel_config=config,
                        core_grid=ttnn.CoreGrid(x=8,y=8))
                    output=partial if output is None else ttnn.add(output,partial)
                actual=ttnn.to_torch(output).reshape(m,n)
                record['chunks'].append({'k_chunk':chunk,'error_to_same_high_operands':error(actual,expected)})
                print(name,record['chunks'][-1],flush=True)
                torch.save({'actual':actual,'expected':expected,'high_a':actual_a,'high_b':actual_b},root/f'{name}_k{chunk}.pt')
                del output
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
            for tensor in [value,b,*parts]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='diagnostic completed; no model qualification claimed'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
