"""Float32 multiply and balanced adds. No dense dot, generic sum, or matrix engine."""
import torch
from torch.nn import functional as F

def pair_sum(x,dim,keepdim=False):
    dim=dim%x.ndim
    y=x.movedim(dim,-1)
    n=y.shape[-1]
    k=1<<(n.bit_length()-1)
    if k<n:
        tail=pair_sum(y[...,k:],-1,True)
        y=y[...,:k]
    else:tail=None
    while y.shape[-1]>1:
        half=y.shape[-1]//2
        y=y.reshape(*y.shape[:-1],half,2)
        y=y[...,0]+y[...,1]
    if tail is not None:y=y+tail
    return y.movedim(-1,dim) if keepdim else y.squeeze(-1)

class VectorSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dim,keep):
        ctx.dim=dim;ctx.keep=keep;ctx.shape=x.shape
        return pair_sum(x,dim,keep)
    @staticmethod
    def backward(ctx,g):
        if not ctx.keep:g=g.unsqueeze(ctx.dim)
        return g.expand(ctx.shape),None,None

def vsum(x,dim=None,keep=False):
    if dim is None:x=x.reshape(-1);dim=0
    return VectorSum.apply(x,dim,keep)

def vmean(x,dim=None,keep=False):
    return vsum(x,dim,keep)*(1./(x.numel() if dim is None else x.shape[dim]))

def vmm(x,y):
    assert x.dtype==y.dtype==torch.float32
    # [M,K] * [N,K] -> products [M,N,K]; reduce K with explicit FP32 additions.
    return pair_sum(x.unsqueeze(1)*y.T.unsqueeze(0),2)

class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b):
        ctx.save_for_backward(x,w)
        return vmm(x,w.T)+b
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        return vmm(g,w) if ctx.needs_input_grad[0] else None,vmm(g.T,x),pair_sum(g,0)

class Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b):
        k=x.shape[-1]
        center=x-pair_sum(x,-1,True)*(1./k)
        inv=(pair_sum(center*center,-1,True)*(1./k)+1e-5).rsqrt()
        y=center*inv
        ctx.save_for_backward(w,inv,y)
        return w*y+b
    @staticmethod
    def backward(ctx,g):
        w,inv,y=ctx.saved_tensors
        n=y.shape[-1]
        gy=g*w
        gx=inv*(gy-pair_sum(gy,-1,True)*(1./n)-y*(pair_sum(gy*y,-1,True)*(1./n)))
        return gx,pair_sum(g*y,0),pair_sum(g,0)

class RepeatChannels(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,n):
        return x.expand(n,-1)
    @staticmethod
    def backward(ctx,g):
        return pair_sum(g,0,True),None

def network(x,p):
    z=Linear.apply(x,p[0],p[1]).relu()
    z=Norm.apply(z,p[2],p[3])
    z=Linear.apply(z,p[4],p[5])
    z=Norm.apply(z,p[6],p[7])
    return Linear.apply(z,p[8],p[9])
