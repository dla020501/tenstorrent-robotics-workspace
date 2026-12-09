"""Run original PyTorch and skill-guided ports on the same real FP32 tensors."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_xla
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops

from act_conv import ConvPatchGrad
from act_norm import Exact
from linkcheck import check

root = Path(__file__).resolve().parent
options = {'optimization_level':'0', 'math_fidelity':'hifi4', 'fp32_dest_acc_en':'true'}
arms = ['norm-native','norm-port','conv-forward','conv-dw-native','conv-dw-port']
parser = argparse.ArgumentParser()
parser.add_argument('arm', choices=arms)
parser.add_argument('--const-off', action='store_true')
args = parser.parse_args()
if args.const_off:
    options['enable_const_eval'] = 'false'
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
torch_xla.set_custom_compile_options(options)
dev = torch_xla.device()
assert torch_xla.runtime.device_type() == 'TT'
arm = args.arm
data = torch.load(root/'inputs'/('layernorm.pt' if arm.startswith('norm') else 'conv.pt'), weights_only=True)
def apply(values, method):
    x, w, b = (values[k] for k in ('x','w','b'))
    if method == 'norm-native':
        return F.layer_norm(x, (x.shape[-1],), w, b, data['eps'])
    if method == 'norm-port':
        return Exact.apply(x, w, b, data['eps'])
    if method == 'conv-forward':
        return F.conv2d(x,w,b,data['stride'],data['pad'],data['dilation'],data['groups'])
    w = w.detach().requires_grad_()
    if method == 'conv-dw-native':
        y = F.conv2d(x,w,b,data['stride'],data['pad'],data['dilation'],data['groups'])
    else:
        y = ConvPatchGrad.apply(x,w,b,data['stride'],data['pad'])
    return torch.autograd.grad(y,w,values['dy'])[0]

def sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def stats(t):
    t = t.detach().cpu()
    finite = t[torch.isfinite(t)]
    return dict(shape=list(t.shape),numel=t.numel(),finite=finite.numel(),nan=int(t.isnan().sum()),
                inf=int(t.isinf().sum()),sha256=sha(t),max_abs=float(finite.abs().max()) if finite.numel() else None,
                finite_l2=float(finite.double().norm()) if finite.numel() else None)
def comparison(t, ref):
    delta = (t.detach().cpu().double()-ref.detach().cpu().double()).abs()
    diffs = delta[delta.isfinite()]
    return {'finite_pairs':diffs.numel(), 'mae':float(diffs.mean()) if diffs.numel() else None,
            'max_abs':float(diffs.max()) if diffs.numel() else None}
host = {k:v for k,v in data.items() if torch.is_tensor(v)}
assert all(item.dtype == torch.float32 and bool(item.isfinite().all()) for item in host.values())
gold = apply(host,arm.replace('-port','-native'))
cpu_same = apply(host,arm)
label = arm+('-const-off' if args.const_off else '')
record = dict(case=arm,options=options,device_before=check(),cpu_torch=torch.__version__,
              torch_xla=version('torch-xla'),pjrt=version('pjrt-plugin-tt'),
              inputs={k:stats(v) for k,v in host.items()},cpu_original=stats(gold),
              same_implementation_cpu=stats(cpu_same),
              reference_code='torch.nn.functional.layer_norm called by nn.LayerNorm, or F.conv2d and torch.autograd.grad',
              same_implementation='Only destination of tensors changes between this CPU comparison and NPU.',
              npu_runs=[])
for rep in range(2):
    try:
        tensors = {k:v.to(dev) for k,v in host.items()}
        result = apply(tensors,arm)
        if rep == 0:
            hlo = xm.get_stablehlo([result])
            (root/'results'/(label+'.mlir')).write_text(hlo)
        output = result.detach().cpu()
        record['npu_runs'].append(dict(attempt=rep+1,output=stats(output),
                              vs_cpu_original=comparison(output,gold),vs_same_implementation_cpu=comparison(output,cpu_same)))
    except RuntimeError as err:
        record['npu_runs'].append(dict(attempt=rep+1,error=str(err)))
        break
record['device_after'] = check()
record['torch_xla_reported_fallback_operations'] = executed_fallback_ops()
(root/'results'/(label+'.json')).write_text(json.dumps(record,allow_nan=False,indent=2))
print(label, record['npu_runs'], flush=True)
