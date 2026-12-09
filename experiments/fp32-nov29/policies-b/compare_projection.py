from pathlib import Path
import json
import sys
import torch
from vector_backend import TTBackend
R=Path(__file__).resolve().parent
def summarize(d):return dict(mae=float(d.abs().mean(dtype=torch.float32)),max=float(d.abs().max()))
def cpu_tree(x,w):
    def add(z):
        if z.shape[1]==1:return z[:,0]
        n=1<<(z.shape[1].bit_length()-1)
        if n<z.shape[1]:return add(z[:,:n])+add(z[:,n:])
        y=z.reshape(z.shape[0],z.shape[1]//2,2,z.shape[2])
        return add(y[:,:,0]+y[:,:,1])
    return add(x.unsqueeze(-1)*w.T.unsqueeze(0))
name=sys.argv[1]
d=torch.load(R/'generated'/f'{name}_real_inputs.pt',weights_only=True)
device=TTBackend()
native=[];matched=[];cpu_round=[];magnitudes=[]
try:
    for x,w in d['pairs']:
        y=device.mm(x,w.T.contiguous());c=x@w.T;v=cpu_tree(x,w)
        native.append((c-y).flatten());matched.append((v-y).flatten());cpu_round.append((v-c).flatten());magnitudes.append(c.abs().flatten())
    repeat=d['cpu_repeat']
    report=dict(demo=11,t=32,projections=len(d['pairs']),cpu_action_repeat=summarize(repeat[0]-repeat[1]),cpu_native_vs_npu_same_input=summarize(torch.cat(native)),cpu_pairwise_vs_npu_same_input=summarize(torch.cat(matched)),cpu_tree_vs_cpu_native=summarize(torch.cat(cpu_round)),output_mean_abs=float(torch.cat(magnitudes).mean(dtype=torch.float32)))
    (R/'results'/f'{name}_projection_parity.json').write_text(json.dumps(report,indent=2)+'\n')
finally:device.close()
