"""One mixed attention/projection/FFN program and one composed backward.

This checks instruction composition and tiled head views, not a complete
RDT block: production normalization and residual modulation remain outside.
"""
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
import ttml
from tenstorrent.persistent_attention import PersistentAttention
from tenstorrent.persistent_ffn import PersistentFFN
from tenstorrent.resident_program import dispatch_program
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/resident_chain_device')
    root.mkdir(exist_ok=True)
    checkpoint=Path('outputs/tenstorrent/checkpoint')
    weights=torch.load((checkpoint/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    cpu=[torch.randn(1,h,n,128).bfloat16() for h,n in [(8,32),(4,32),(4,32)]]
    cpu += [weights['model.blocks.0.'+name+'.weight'].bfloat16().reshape(1,1,*weights['model.blocks.0.'+name+'.weight'].shape)
            for name in ['attn.wo','ffn.w1','ffn.w3','ffn.w2']]
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path('tenstorrent/resident_program.py'),Path('tenstorrent/persistent_attention.py'),Path('tenstorrent/persistent_ffn.py'),
                 *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json'
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic()
    context.open_device([1,1],[0])
    try:
        device=context.get_device()
        report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        inputs=[ttml.autograd.Tensor.from_numpy(p.float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for p in cpu]
        for p in inputs:
            p.set_requires_grad(True)
        mask=ttml.autograd.Tensor.from_numpy((torch.arange(32)<28).reshape(1,1,1,32).expand(1,1,32,32).float().contiguous().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
        attended=PersistentAttention.apply(*inputs[:3],mask,{})
        projected=DirectLinear.apply(ttml.ops.multi_head_utils.heads_fusion(attended),inputs[3],None,{})
        baseline=PersistentFFN.apply(projected,*inputs[4:],{})
        seed=ttnn.from_torch(torch.randn(1,1,32,1024).bfloat16(),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        baseline.set_grad(seed)
        baseline.backward(False)
        expected=[torch.from_numpy(baseline.to_numpy(ttnn.float32)),*[ttnn.to_torch(p.get_grad()).float() for p in inputs]]
        context.reset_graph()
        values=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in inputs]
        q,k,v,wo,w1,w3,w2=values
        score,prob=[ttnn.empty((1,8,32,32),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device) for _ in range(2)]
        attn=ttnn.empty_like(q)
        proj=ttnn.empty((1,1,32,1024),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        gate,up,act=[ttnn.empty((1,1,32,2816),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for _ in range(3)]
        out=ttnn.empty_like(proj)
        tensors=[q,k,v,mask.get_value(ttml.autograd.PreferredPrecision.NATIVE),wo,w1,w3,w2,score,prob,attn,proj,gate,up,act,out]
        forward=[[0,0,1,8,32,32,128,0,0,8,8,4,0],[1,8,3,9,32,32,0,0,0,8,8,1,0],
                 [0,9,2,10,32,128,32,0,1,8,8,4,1],[0,10,4,11,32,1024,1024,0,0,1,1,1,2],
                 [0,11,5,12,32,2816,1024,0,0,1,1,1,2],[0,11,6,13,32,2816,1024,0,0,1,1,1,2],
                 [4,12,13,14,32,2816,0,0,0,1,1,1,1],[0,14,7,15,32,1024,2816,0,0,1,1,1,2]]
        programs={}
        report['stage']='one eight-phase mixed forward'
        result.write_text(json.dumps(report,indent=2))
        dispatch_program(tensors,forward,programs)
        extra=[seed,*[ttnn.empty_like(t) for t in [act,w2,gate,up,w1,w3,proj,proj,proj,proj,wo,prob,prob,q,k,v,k,v]]]
        tensors+=extra
        backward=[[0,16,7,17,32,2816,1024,0,1,1,1,1,2],[0,16,14,18,1024,2816,32,1,1,1,1,1,2],
                  [5,12,13,19,32,2816,0,0,0,1,1,1,2,17,20],
                  [0,19,11,21,2816,1024,32,1,1,1,1,1,2],[0,20,11,22,2816,1024,32,1,1,1,1,1,2],
                  [0,19,5,23,32,1024,2816,0,1,1,1,1,2],[0,20,6,24,32,1024,2816,0,1,1,1,1,2],
                  [6,23,24,25,32,1024,0,0,0,1,1,1,1],
                  [0,25,4,26,32,1024,1024,0,1,1,1,1,2],[0,25,10,27,1024,1024,32,1,1,1,1,1,2],
                  [0,26,2,28,32,32,128,0,0,8,8,4,0],[2,9,28,29,32,32,0,0,0,8,8,8,0],
                  [0,29,1,30,32,128,32,0,1,8,8,4,1],
                  [0,29,0,31,32,128,32,1,1,8,8,8,1],[3,31,31,33,32,128,0,0,0,4,8,8,1],
                  [0,9,26,32,32,128,32,1,1,8,8,8,1],[3,32,32,34,32,128,0,0,0,4,8,8,1]]
        tensors[31]=ttnn.empty_like(q)
        tensors[32]=ttnn.empty_like(q)
        report['stage']='one seventeen-phase mixed backward'
        result.write_text(json.dumps(report,indent=2))
        dispatch_program(tensors,backward,programs)
        actual=[ttnn.to_torch(tensors[i]).float() for i in [15,30,33,34,27,21,22,18]]
        report['forward_and_seven_vjps_bitwise_exact']=[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)) for a,b in zip(actual,expected)]
        report['programs']={'forward':1,'backward':1}
        report['phases']={'forward':len(forward),'backward':len(backward)}
        torch.save({'actual':actual,'expected':expected},root/'evidence.pt')
        assert all(report['forward_and_seven_vjps_bitwise_exact'])
        report['passed']=True
        report['stage']='complete'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
