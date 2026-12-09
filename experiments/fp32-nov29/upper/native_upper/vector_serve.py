"""Strict vector actor; inference compile graph and operation counts recorded per process."""
from pathlib import Path
from multiprocessing.connection import Connection
import json
import sys
import torch,torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.debug.metrics as met
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from vector_ops import network

def main():
    torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    d=torch_xla.device()
    assert torch_xla.runtime.device_type()=='TT'
    pipe=Connection(int(sys.argv[1]))
    bun=torch.load(ROOT.parent/'input.pt',weights_only=True)
    names=bun['policy']['names']
    weights={}
    for tag in ('resident_cpu_vector','resident_xla_vector'):
        ck=torch.load(ROOT/f'{tag}.pt',weights_only=True)['policy']
        weights[tag]=[ck[n].to(d) for n in names]
    calls=0;met.clear_all()
    with torch.no_grad():
        while True:
            msg=pipe.recv()
            if msg is None:break
            key,x=msg
            y=network(torch.from_numpy(x).to(d),weights[key])
            if calls==0:
                hlo=xm.get_stablehlo([y])
                assert 'stablehlo.dot' not in hlo and 'stablehlo.reduce' not in hlo
                (ROOT.parent/'inference.stablehlo.mlir').write_text(hlo)
            pipe.send(y.cpu().numpy())
            calls+=1
    c={k:met.counter_value(k) for k in met.counter_names()}
    (ROOT.parent/'inference.json').write_text(json.dumps(dict(submitted_batches=calls,counters=c,
                   aten_fallback={k:v for k,v in c.items() if k.startswith('aten::') and v}),indent=2)+'\n')
    pipe.close()
if __name__=='__main__':main()
