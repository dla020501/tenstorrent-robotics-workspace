"""Serve primitive-layernorm pure XLA inference while native PhysX stays in Python 3.8."""
import sys
from pathlib import Path
from multiprocessing.connection import Connection
import json
import numpy as np
import torch,torch_xla
import torch_xla.debug.metrics as met
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from resident_ppo import linear_net

def main():
    torch.set_num_threads(1)
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    d=torch_xla.device()
    assert torch_xla.runtime.device_type()=='TT'
    pipe=Connection(int(sys.argv[1]))
    bundle=torch.load(ROOT.parent/'input.pt',weights_only=True)
    names=bundle['policy']['names']
    weights={}
    for tag in ['resident_cpu_primitive','resident_xla_primitive','old_hybrid','updated_cpu']:
        model=torch.load(ROOT/f'{tag}.pt',weights_only=True)['policy']
        weights[tag]=[model[k].to(d) for k in names]
    met.clear_all()
    calls=0
    with torch.no_grad():
        while True:
            msg=pipe.recv()
            if msg is None:break
            tag,x=msg
            out=linear_net(torch.from_numpy(x).to(d),weights[tag],True).cpu().numpy()
            pipe.send(out)
            calls+=1
    counts={k:met.counter_value(k) for k in met.counter_names()}
    (ROOT.parent/'xla_inference.json').write_text(json.dumps(dict(calls=calls,device=str(d),counters=counts,
                          aten_fallback={k:v for k,v in counts.items() if k.startswith('aten::') and v}),indent=2)+'\n')
    pipe.close()
if __name__=='__main__':main()
