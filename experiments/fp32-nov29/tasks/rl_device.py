"""Keep the eight trained actor heads in Blackhole memory throughout evaluation."""
import hashlib,json,sys,os
from pathlib import Path
from multiprocessing.connection import Listener
import torch
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops

def main():
    root=Path(sys.argv[1]);sock=sys.argv[2]
    torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    dev=torch_xla.device()
    keys={};blocks={};calls=0
    for method in ['OpenVLA','RL4VLA','VLA-RFT','RLinf-VLA']:
        for tr,w in torch.load(root/f'rl-{method}.pt',weights_only=True).items():
            sha=hashlib.sha256(w.contiguous().numpy().tobytes()).hexdigest()
            if sha not in blocks:blocks[sha]=[s.contiguous().to(dev) for s in w.split(128,dim=0)]
            keys[(method,tr,'tt')]=sha
    torch_xla.sync(wait=True)
    with Listener(sock) as sock, sock.accept() as c:
        while True:
            req=c.recv()
            if req is None:break
            obs,select=req
            x=torch.from_numpy(obs).reshape(1,-1).to(dev)
            results={}
            for sha in {keys[k] for k in select}:
                pieces=[]
                for w in blocks[sha]:
                    a=w*x
                    while a.shape[1]>1:
                        z=a.reshape(a.shape[0],a.shape[1]//2,2);a=z[:,:,0]+z[:,:,1]
                    pieces.append(a.reshape(-1))
                y=torch.cat(pieces)
                if calls==0:
                    hlo=xm.get_stablehlo([y]);assert all(t not in hlo for t in ('stablehlo.dot','xf64','bf16','xf16'));(root/'rl_eval_vector.mlir').write_text(hlo)
                results[sha]=y.cpu().numpy().reshape(1,1,256)
            c.send({k:results[keys[k]] for k in select})
            calls+=1
            if calls==1 or calls%35==0:(root/'rl_eval_device.json').write_text(json.dumps({'prefix_calls':calls,'unique_fp32_weights':len(blocks),'physical_chip':os.environ['TT_VISIBLE_DEVICES'],'fallback':executed_fallback_ops()}))
if __name__=='__main__':main()
