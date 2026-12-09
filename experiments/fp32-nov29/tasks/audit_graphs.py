"""Re-lower and execute all shapes used by the ACT, PushT and RL worker, preserving StableHLO."""
import ast,json,re
from pathlib import Path
import torch,torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from worker import mm
base=Path(__file__).parent
out=base/'strict/audited-graphs';out.mkdir(exist_ok=True)
spec=set()
for f in ['act-run/worker.json','diffusion-run/worker.json','strict/worker.json','rl-run/worker.json']:
    spec.update(ast.literal_eval(k) for k in json.loads((base/f).read_text())['shapes'])
torch.set_num_threads(1);torch.manual_seed(182)
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
dev=torch_xla.device();report={}
for m,k,n in sorted(spec):
    a=torch.randn(m,k);b=torch.randn(k,n)
    chunk=lambda a,b:[mm(l,r) for l,r in zip(a.split(1024,1),b.split(1024,0))]
    def contract(a,b):
        pieces=chunk(a,b)
        while len(pieces)>1:pieces=[pieces[i]+pieces[i+1] if i+1<len(pieces) else pieces[i] for i in range(0,len(pieces),2)]
        return pieces[0]
    x=contract(a.to(dev),b.to(dev));hlo=xm.get_stablehlo([x]);p=out/f'{m}x{k}x{n}.mlir';p.write_text(hlo)
    pattern=r'(?:^|[x<, (])(bf16|f16|f64)(?=[>,) \n])'
    wrong=re.findall(pattern,hlo);assert not wrong and 'stablehlo.dot' not in hlo and 'stablehlo.custom_call' not in hlo
    y=x.cpu();ref=contract(a,b);err=(y-ref).abs()
    report[p.name]=dict(m=m,k=k,n=n,mean_error_same_order=err.mean().item(),max_error_same_order=err.max().item(),low_precision_types=wrong,dot_general=0,custom_call=0)
(out.parent/'audit_graphs.json').write_text(json.dumps({'probes':report,'fallback':executed_fallback_ops()},indent=2))
