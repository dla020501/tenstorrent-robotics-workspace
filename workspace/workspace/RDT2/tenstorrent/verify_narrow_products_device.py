"""Real-shape bit-split transport and asymmetric matrix-product attribution."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.mantissa_split import split
from tenstorrent.verify_split_matmul_device import error
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');source=base/'split_accumulation_device'
    root=base/'narrow_products_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/mantissa_split.py'),Path('tenstorrent/kernels/mantissa_split/worker.cpp'),
           source/'forward_k3584.pt',source/'dx_k512.pt']
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
            'full_model_qualification_claimed':False,
            'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
        for name,path in [('forward',source/'forward_k3584.pt'),('dx',source/'dx_k512.pt')]:
            data=torch.load(path,weights_only=True,mmap=True);m,k=data['high_a'].shape;n=data['high_b'].shape[-1]
            a,b=[ttnn.from_torch(v.reshape(1,1,*v.shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
                 for v in [data['high_a'],data['high_b']]]
            ah,al=split(a);bh,bl=split(b)
            record={'name':name,'split_checks':{},'product_errors':{}}
            for label,original,high,low in [('a',data['high_a'],ah,al),('b',data['high_b'],bh,bl)]:
                high_cpu=ttnn.to_torch(high).reshape_as(original).float();low_cpu=ttnn.to_torch(low).reshape_as(original).float()
                words=original.bfloat16().view(torch.int16).to(torch.int32)&65535
                expected_high=((words&0xFFF0)<<16).view(torch.float32)
                record['split_checks'][label]={'high_bits_exact':torch.equal(high_cpu,expected_high),
                    'reconstruction_exact':torch.equal(high_cpu+low_cpu,original)}
                assert all(record['split_checks'][label].values()),record
            combinations={'baseline':[(a,b)],'split_a':[(al,b),(ah,b)],'split_b':[(a,bl),(a,bh)],
                          'split_both':[(al,bl),(al,bh),(ah,bl),(ah,bh)]}
            for mode,pairs in combinations.items():
                output=None
                for first,second in pairs:
                    part=ttnn.matmul(first,second,dtype=ttnn.float32,compute_kernel_config=config,
                        core_grid=ttnn.CoreGrid(x=8,y=8))
                    output=part if output is None else ttnn.add(output,part)
                actual=ttnn.to_torch(output).reshape(m,n)
                record['product_errors'][mode]=error(actual,data['expected'])
                ttnn.deallocate(output)
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
            for tensor in [a,b,ah,al,bh,bl]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='attribution completed; no model gates changed'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
