from pathlib import Path
import hashlib,json,torch
import numpy as np
from vector_backend import TTBackend,TTLinear
ROOT=Path(__file__).resolve().parent
OLD=Path('/data/s2/minseok/vla7')
def save(name,v):
    p=ROOT/'records'/(name+'.json')
    q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False));q.replace(p)
def fp(t):
    assert t.dtype==torch.float32,t.dtype
    return t
def metric(a,b):
    d=(fp(a.detach())-fp(b.detach())).flatten()
    assert torch.isfinite(d).all()
    return dict(mae=fp(d.abs().mean()).item(),max_abs=fp(d.abs().max()).item(),rmse=fp(d.square().mean().sqrt()).item(),count=d.numel(),dtype='float32')
def snap(m):
    return {k:fp(p.detach()).clone() for k,p in m.named_parameters()}
def digest(sd):
    h=hashlib.sha256()
    for k,v in sd.items():h.update(k.encode());h.update(fp(v).contiguous().numpy().tobytes())
    return h.hexdigest()
def gradient(m): return {k:fp(p.grad.detach()).clone() for k,p in m.named_parameters()}
def flatten(sd):return torch.cat([fp(v).flatten() for v in sd.values()])
def update(head,be,mode,lr,step_grad):
    if mode=='cpu':
        with torch.no_grad():
            for k,p in head.named_parameters():p.add_(step_grad[k],alpha=-lr)
    else:
        if be.con is None:be.start()
        be.con.send(dict(type='sgd',initial={k:p.detach().numpy() for k,p in head.named_parameters()},grad={k:g.numpy() for k,g in step_grad.items()},lr=np.float32(lr)))
        out=be.con.recv()
        with torch.no_grad():
            for k,p in head.named_parameters():p.copy_(torch.from_numpy(out[k]))
        be.counts['xla_sgd_step']+=1
