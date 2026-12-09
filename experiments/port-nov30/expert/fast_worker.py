"""SFPU dot product with host bit-index permutation, contiguous halving and resident frozen weights. No host arithmetic on products or partial sums."""
from multiprocessing.connection import Listener
from pathlib import Path
import json,os,sys
import torch,torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
def layout(n):
    pieces=[];parts=[];i=0
    while i<n:
        k=1<<((n-i).bit_length()-1);bits=(k-1).bit_length()
        p=[int(format(x,'0'+str(bits)+'b')[::-1],2)+i for x in range(k)] if bits else [i]
        parts.extend(p);pieces.append((i,k));i+=k
    return torch.tensor(parts),pieces
def contract(a,w,pieces):
    product=a.unsqueeze(-1)*w.unsqueeze(0);values=[]
    for i,k in pieces:
        v=product[:,i:i+k,:]
        while k>1:
            k//=2;v=v[:,:k,:]+v[:,k:,:]
        values.append(v[:,0,:])
    result=values.pop()
    while values:result=values.pop()+result
    return result
def main():
    path=sys.argv[1];root=Path(sys.argv[2]);torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    d=torch_xla.device();assert torch_xla.runtime.device_type()=='TT'
    weights={};layouts={};graphs={};calls=hits=0
    with Listener(path) as listener,listener.accept() as conn:
        while True:
            item=conn.recv()
            if item is None:break
            if len(item)==3:
                x,b,key=item
            else:
                x,b=item;key=None
            a=torch.from_numpy(x);k=a.shape[1]
            assert a.dtype is torch.float32
            if k not in layouts:layouts[k]=layout(k)
            perm,pieces=layouts[k]
            if b is not None:
                wh=torch.from_numpy(b)
                assert wh.dtype is torch.float32 and wh.shape[0]==k
                wb=wh.index_select(0,perm)
                width=wb.shape[1]
                # Limit temporary broadcast product to about 0.4 GB. All FP32 lanes share the same original addition tree.
                available=max(32,100000000//(min(256,len(a))*k))
                tiles=min(2048,1<<(available.bit_length()-1))
                tile=min(width,tiles)
                blocks=[wb[:,j:j+tile].contiguous().to(d) for j in range(0,width,tile)]
                bundle=(width,tile,blocks)
                if key is not None:weights[key]=bundle
            else:
                bundle=weights[key];hits+=1
            width,tile,blocks=bundle
            rows=[]
            for i in range(0,len(a),256):
                xdev=a[i:i+256].index_select(1,perm).contiguous().to(d)
                parts=[]
                for j,w in enumerate(blocks):
                    y=contract(xdev,w,pieces)
                    shape=(xdev.shape[0],k,w.shape[1]);tag=str(shape)
                    if tag not in graphs:
                        hlo=xm.get_stablehlo([y])
                        forbidden=[v for v in ['stablehlo.dot','stablehlo.reduce','stablehlo.custom_call','bf16','f16','f64'] if v in hlo]
                        assert not forbidden,forbidden
                        hdir=root/'hlo';hdir.mkdir(exist_ok=True);(hdir/('x'.join(map(str,shape))+'.mlir')).write_text(hlo)
                        graphs[tag]=dict(dot=0,floating_point='f32',pairing='bit-reversed contiguous halves',checked_before_download=True)
                    parts.append(y.cpu())
                rows.append(torch.cat(parts,1))
            out=torch.cat(rows,0);assert tuple(out.shape)==(len(a),width);conn.send(out.numpy())
            calls+=1
            if calls==1 or calls%50==0:
                (root/'worker.json').write_text(json.dumps(dict(shapes=graphs,fallback=executed_fallback_ops(),chip=os.environ['TT_VISIBLE_DEVICES'],device=str(d),requests=calls,resident_weights=len(weights),cache_hits=hits)))
    (root/'worker.json').write_text(json.dumps(dict(shapes=graphs,fallback=executed_fallback_ops(),chip=os.environ['TT_VISIBLE_DEVICES'],device=str(d),requests=calls,resident_weights=len(weights),cache_hits=hits)))
if __name__=='__main__':main()
