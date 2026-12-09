"""Deterministic FP32 control inputs for probability, reduction and linear algebra probes."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

import torch
import torch_xla
from torch_xla.debug import metrics
from torch_xla.core import xla_model as xm

ROOT = Path(__file__).resolve().parent

def fixture():
    rng = torch.Generator().manual_seed(199511)
    base = torch.randn(4, 6, 6, generator=rng, dtype=torch.float32)
    a = base @ base.mT + 2 * torch.eye(6)
    u = torch.linalg.cholesky(a)
    b = torch.randn(4, 6, 3, generator=rng, dtype=torch.float32)
    logits = torch.tensor([-.9, .2, 1.1, -.4])
    p = logits.softmax(-1)
    x = torch.randn(4, 6, generator=rng, dtype=torch.float32)
    common_uniform = torch.rand(4096, generator=rng, dtype=torch.float32)
    return a, u, b, p, x, common_uniform

def apply(op, values):
    a, l, b, p, x, uniform = values
    if op == 'cholesky_unrolled':
        rows = []
        zero = torch.zeros_like(a[:,0,0])
        for i in range(a.shape[-1]):
            row = []
            for j in range(i + 1):
                residual = a[:,i,j]
                for k in range(j):
                    residual = residual - row[k] * (row[k] if i == j else rows[j][k])
                row.append(residual.sqrt() if i == j else residual / rows[j][j])
            rows.append(row)
        return torch.stack([torch.stack(row + [zero] * (a.shape[-1] - len(row)), -1)
                            for row in rows], -2)
    if op == 'triangular_unrolled':
        rows = []
        for i in range(l.shape[-1]):
            residual = b[:,i,:]
            for j in range(i):
                residual = residual - l[:,i,j,None] * rows[j]
            rows.append(residual / l[:,i,i,None])
        return torch.stack(rows, dim=1)
    if op == 'sum': return x.sum(-1)
    if op == 'logsumexp': return torch.logsumexp(x, -1)
    if op == 'variance': return x.var(-1, correction=0)
    if op == 'cholesky_ex': return torch.linalg.cholesky_ex(a, check_errors=False)
    if op == 'cholesky': return torch.linalg.cholesky(a)
    if op == 'solve': return torch.linalg.solve(a,b)
    if op == 'solve_ex': return torch.linalg.solve_ex(a, b, check_errors=False)
    if op == 'triangular': return torch.linalg.solve_triangular(l, b, upper=False)
    if op == 'qr': return torch.linalg.qr(a)
    if op == 'slogdet': return torch.linalg.slogdet(a)
    if op == 'eigvalsh': return torch.linalg.eigvalsh(a)
    if op == 'svdvals': return torch.linalg.svdvals(a)
    if op == 'normal_logprob':
        return torch.distributions.Normal(torch.zeros_like(x), torch.ones_like(x), validate_args=False).log_prob(x)
    if op == 'mvn_from_cov_logprob':
        return torch.distributions.MultivariateNormal(torch.zeros_like(x), covariance_matrix=a, validate_args=False).log_prob(x)
    if op == 'mvn_logprob':
        return torch.distributions.MultivariateNormal(torch.zeros_like(x), scale_tril=l, validate_args=False).log_prob(x)
    if op == 'categorical':
        return torch.distributions.Categorical(probs=p, validate_args=False).sample((4096,))
    if op == 'multinomial': return p.multinomial(4096, replacement=True)
    if op == 'cdf_boundaries': return p.cumsum(-1)
    if op == 'inverse_cdf_unrolled':
        threshold = p[:1]
        out = (uniform >= threshold).to(torch.int32)
        for i in range(1, p.numel()):
            threshold = threshold + p[i:i+1]
            out = out + (uniform >= threshold).to(torch.int32)
        return out
    if op == 'inverse_cdf': return (uniform[:, None] >= p.cumsum(-1)[None, :]).sum(-1)
    raise KeyError(op)

def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()

def tuple_out(x):
    return list(x) if isinstance(x, tuple) else [x]

def stats(x,y):
    xf, yf = x.float(), y.float()
    diff = (yf-xf).abs()
    return dict(shape=list(y.shape), dtype=str(y.dtype),finite=bool(torch.isfinite(y).all()),
                mae=float(diff.mean()),max_abs=float(diff.max()), unequal_values=int((x!=y).sum()), bit_equal=bool(torch.equal(x,y)))

def distribution(x,p):
    invalid = int(((x < 0) | (x >= p.numel())).sum())
    valid = x[(x>=0) & (x < p.numel())]
    hist = torch.bincount(valid,minlength=p.numel()).float() / x.numel()
    return dict(histogram=hist.tolist(),invalid=invalid,tv_to_target=float((hist-p).abs().sum()/2))

def main(op):
    torch.set_num_threads(1)
    torch.manual_seed(481)
    values = fixture()
    cpu = tuple_out(apply(op,values))
    official = {'cholesky_unrolled':'cholesky','triangular_unrolled':'triangular'}
    gold = tuple_out(apply(official[op], values)) if op in official else None
    target = ROOT / 'rows' / (op+'.json')
    out = dict(operation=op,physical_chip=19,inputs_sha256=[digest(v) for v in values],
               cpu_sha256=[digest(v) for v in cpu],cpu_finite=all(bool(v.isfinite().all()) for v in cpu))
    target.write_text(json.dumps(out))
    torch_xla.set_custom_compile_options(dict(optimization_level='0',math_fidelity='hifi4',fp32_dest_acc_en='true'))
    device=torch_xla.device()
    device_values=tuple(v.to(device) for v in values)
    torch_xla.sync(wait=True)
    xm.set_rng_state(481, device)
    stage='dispatch'
    metrics.clear_all()
    try:
        tensors=tuple_out(apply(op,device_values))
        out['return_device_types']=[v.device.type for v in tensors]
        out['pre_graph_fallbacks']=metrics.executed_fallback_ops()
        stage='stablehlo_description'
        hlo=xm.get_stablehlo(tensors)
        (ROOT/'ir'/(op+'.mlir')).write_text(hlo)
        out['stablehlo_counts']=dict(collections.Counter(re.findall(r'stablehlo\.([a-zA-Z0-9_]+)',hlo)))
        stage='sync'
        torch_xla.sync(wait=True)
        out['before_readback_fallbacks']=metrics.executed_fallback_ops()
        stage='readback'
        evaluated=[v.cpu() for v in tensors]
        out['final_fallbacks']=metrics.executed_fallback_ops()
        out['device_sha256']=[digest(v) for v in evaluated]
        out['success']=True
        if op in ('multinomial','categorical'):
            out['distribution']={'samples_per_backend':cpu[0].numel(),'target':values[3].tolist(),
                    'cpu':distribution(cpu[0],values[3]),'device':distribution(evaluated[0],values[3])}
        else:
            out['comparison']=[stats(x,y) for x,y in zip(cpu,evaluated)]
        if op == 'cdf_boundaries':
            out['cdf_boundaries']={'cpu':cpu[0].tolist(),'device':evaluated[0].tolist()}
        if op.startswith('inverse_cdf'):
            out['out_of_range_per_backend']=[int(((c<0)|(c>=4)).sum()) for c in (cpu[0],evaluated[0])]
        if gold is not None:
            out['device_vs_native_torch_cpu']=[stats(x,y) for x,y in zip(gold,evaluated)]
        if op in ('cholesky','cholesky_ex','cholesky_unrolled','solve','solve_ex','triangular','triangular_unrolled','qr'):
            a,l,b,*_=values
            for key, results in [('cpu',cpu),('device',evaluated)]:
                c=results[0]
                if op.startswith('cholesky'): err=(c @ c.mT - a).abs()
                elif op.startswith('solve'): err=(a@c-b).abs()
                elif op.startswith('triangular'): err=(l@c-b).abs()
                else: err=(c@results[1]-a).abs()
                out[key+'_reconstruction_max_abs']=float(err.max())
        stage='complete'
    except Exception as e:
        out['success']=False
        out['error']=repr(e)[:800]
        out['final_fallbacks']=metrics.executed_fallback_ops()
        import traceback
        traceback.print_exc()
    finally:
        out['stage']=stage
        target.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        print('RESULT',op,out.get('success'),stage,out.get('final_fallbacks'),flush=True)
if __name__=='__main__':
    main(sys.argv[1])
