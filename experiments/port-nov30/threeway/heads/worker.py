"""FP32 XLA worker for linear layers in a separately installed policy environment."""
import os,sys,json
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np
import torch
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops

def mm(a,b):
    k=a.shape[-1]
    n=1<<(k-1).bit_length()
    left=torch.nn.functional.pad(a,(0,n-k))
    right=torch.nn.functional.pad(b.T,(0,n-k)).T
    z=left.unsqueeze(-1)*right.unsqueeze(0)
    while z.shape[1]>1:
        v=z.reshape(z.shape[0],z.shape[1]//2,2,z.shape[2]);z=v[:,:,0]+v[:,:,1]
    return z[:,0]
def main():
    path=sys.argv[1];root=Path(sys.argv[2])
    torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    dev=torch_xla.device(); shapes={}
    with Listener(path) as s, s.accept() as c:
        while True:
            req=c.recv()
            if req is None:break
            a,b=req
            assert a.dtype==b.dtype==np.float32 and a.ndim==b.ndim==2 and a.shape[1]==b.shape[0]
            val=np.empty((len(a),b.shape[1]),np.float32)
            # Chunk large contractions and output axes to bound device scratch.
            for i in range(0,len(a),64):
                for j in range(0,b.shape[1],64):
                    blocks=[]
                    for p in range(0,a.shape[1],1024):
                        l=torch.from_numpy(a[i:i+64,p:p+1024].copy()).to(dev)
                        r=torch.from_numpy(b[p:p+1024,j:j+64].copy()).to(dev)
                        blocks.append(mm(l,r))
                    while len(blocks)>1:
                        blocks=[blocks[k]+blocks[k+1] if k+1<len(blocks) else blocks[k] for k in range(0,len(blocks),2)]
                    y=blocks[0]
                    shape=(min(64,len(a)-i),a.shape[1],min(64,b.shape[1]-j))
                    if str(shape) not in shapes:
                        hlo=xm.get_stablehlo([y]); forbidden=[t for t in ('stablehlo.dot','bf16','xf16','xf64','stablehlo.custom_call') if t in hlo]
                        if forbidden:raise ValueError(forbidden)
                        shapes[str(shape)]=dict(dot=0,floating_point='f32',checked_before_download=True)
                    val[i:i+64,j:j+64]=y.cpu().numpy()
            from hardware import attest_worker
            attest_worker(root)
            c.send(val)
            (root/'worker.json').write_text(json.dumps({'shapes':shapes,'fallback':executed_fallback_ops(),'device':str(dev),'chip':os.environ['TT_VISIBLE_DEVICES']}))
if __name__=='__main__':main()
