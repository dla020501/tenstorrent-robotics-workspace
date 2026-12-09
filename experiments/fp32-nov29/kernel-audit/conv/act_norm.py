import torch
import torch.nn.functional as F
def tree(x,dim):
    value=x.movedim(dim,-1)
    size=value.shape[-1]
    value=F.pad(value,(0,(1<<(size-1).bit_length())-size))
    while value.shape[-1]>1:
        pair=value.reshape(*value.shape[:-1],value.shape[-1]//2,2)
        value=pair[...,0]+pair[...,1]
    return value.movedim(-1,dim)
class Exact(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,eps):
        n=x.shape[-1];center=x-tree(x,-1)/n
        inv=(tree(center*center,-1)/n+eps).rsqrt()
        u=center*inv;ctx.save_for_backward(u,inv,w)
        return u*w+b
    @staticmethod
    def backward(ctx,g):
        u,inv,w=ctx.saved_tensors;n=u.shape[-1];gg=g*w
        dx=(gg-tree(gg,-1)/n-u*tree(gg*u,-1)/n)*inv
        return dx,tree((g*u).reshape(-1,n),0).reshape(-1),tree(g.reshape(-1,n),0).reshape(-1),None
class VectorNorm(torch.nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.weight=layer.weight;self.bias=layer.bias;self.eps=layer.eps
        assert len(layer.normalized_shape)==1
    def forward(self,x):return Exact.apply(x,self.weight,self.bias,self.eps)
def patch(model):
    names=[n for n,v in model.named_modules() if isinstance(v,torch.nn.LayerNorm)]
    for name in names:model.set_submodule(name,VectorNorm(model.get_submodule(name)))
    return names
