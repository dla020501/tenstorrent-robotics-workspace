"""FP32 XLA reductions, layer normalization and explicit Gaussian backward on the resident device."""
import math
import torch
from torch import nn
from decplm_mujoco.backend import AccurateLinear
from decplm_mujoco.npu_math import sum_fp32,mean_fp32

class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,eps):
        size=x.shape[-1]
        mean=sum_fp32(x,-1,True)/size
        centered=x-mean
        var=sum_fp32(centered*centered,-1,True)/size
        inv=torch.rsqrt(var+eps)
        z=centered*inv
        ctx.save_for_backward(z,inv,w)
        return z*w+b
    @staticmethod
    def backward(ctx,grad):
        z,inv,w=ctx.saved_tensors
        g=grad*w
        width=g.shape[-1]
        dx=(g-sum_fp32(g,-1,True)/width-z*(sum_fp32(g*z,-1,True)/width))*inv
        return dx,sum_fp32(grad*z,0),sum_fp32(grad,0),None

class AccurateNorm(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.weight,self.bias,self.eps=old.weight,old.bias,old.eps
    def forward(self,x):
        return _Norm.apply(x,self.weight,self.bias,self.eps)

def patch(model):
    for name,layer in list(model.named_modules()):
        if isinstance(layer,nn.Linear): model.set_submodule(name,AccurateLinear.from_linear(layer))
        if isinstance(layer,nn.LayerNorm): model.set_submodule(name,AccurateNorm(layer))

class ExactGaussian(torch.autograd.Function):
    @staticmethod
    def forward(ctx,action_mean,logstd,actions):
        delta=actions-action_mean
        inv_var=torch.exp(-2.*logstd)
        ctx.save_for_backward(delta,inv_var)
        return -.5*delta.square()*inv_var-logstd-.5*math.log(2.*math.pi)
    @staticmethod
    def backward(ctx,grad):
        delta,inv_var=ctx.saved_tensors
        return grad*delta*inv_var,sum_fp32(grad*(delta.square()*inv_var-1.),0).reshape(1,3),None
