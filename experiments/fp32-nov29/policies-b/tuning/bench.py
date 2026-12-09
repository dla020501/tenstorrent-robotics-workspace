"""Time contraction-equivalent FP32 pairings on the same observed SmolVLA activation and actual expert weight."""
import json,time,sys,os
from pathlib import Path
import numpy as np
import torch,torch_xla
import torch_xla.core.xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
root=Path(__file__).resolve().parents[1];out=root/'tuning/bench.json'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from original_worker import mm as reference
def bitrev(n):
    bits=(n-1).bit_length()
    if not bits:return np.array([0])
    return np.array([int(format(x,'0'+str(bits)+'b')[::-1],2) for x in range(n)])
def layouts(n):
    i=0;sub=[]
    while i<n:
        k=1<<((n-i).bit_length()-1)
        sub.append((i,k,torch.from_numpy(bitrev(k)+i)));i+=k
    return sub
def hostperm(x,w,segments):
    perm=torch.cat([p for _,_,p in segments])
    return x[:,perm].contiguous(),w[perm,:].contiguous()
def vector(x,w,segments):
    terms=[];prod=x.unsqueeze(-1)*w.unsqueeze(0)
    for i,k,_ in segments:
        z=prod[:,i:i+k,:]
        while k>1:
            k//=2
            z=z[:,:k,:]+z[:,k:,:]
        terms.append(z[:,0,:])
    y=terms.pop()
    while terms:y=terms.pop()+y
    return y
def main():
    torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    d=torch_xla.device();assert torch_xla.runtime.device_type()=='TT'
    b=torch.load(root/'generated/smol_expert_layer_inputs.pt',map_location='cpu',weights_only=True)
    items=[('gate',b['x'],b['w'].T.contiguous()),('transpose',b['dy'],b['w'])]
    record=[]
    for label,a,w in items:
        s=layouts(a.shape[1]);pa,pw=hostperm(a,w,s);gold=vector(pa,pw,s)
        for algorithm,tile in [('original',128),('contiguous',128),('contiguous',512),('contiguous',2048)]:
            times=[]
            for rep in range(3):
                start=time.monotonic()
                result=[]
                for j in range(0,w.shape[1],tile):
                    if algorithm=='original':
                        pieces=[]
                        for k in range(0,a.shape[1],1024):
                            x0=a[:,k:k+1024].contiguous().to(d);w0=w[k:k+1024,j:j+tile].contiguous().to(d)
                            pieces.append(reference(x0,w0))
                        y=pieces[0]
                        for val in pieces[1:]:y=y+val
                    else:
                        y=vector(pa.to(d),pw[:,j:j+tile].contiguous().to(d),s)
                    if rep==0 and j==0:
                        hlo=xm.get_stablehlo([y])
                        assert all(v not in hlo for v in ['stablehlo.dot','stablehlo.reduce','stablehlo.custom_call','bf16','f16','f64'])
                    result.append(y.cpu())
                result=torch.cat(result,dim=1)
                times.append(time.monotonic()-start)
            delta=(result-gold).abs();r=dict(label=label,tile=tile,algo=algorithm,times=times,max=float(delta.max()),equal=bool(torch.equal(result,gold)),fallback=executed_fallback_ops())
            record.append(r);out.write_text(json.dumps(record,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':main()
