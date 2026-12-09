"""Preserve native PyTorch Conv2d forward, dInput and dBias. Rewrite only dWeight for selected pointwise layers."""
import torch
import torch.nn.functional as F

class PointWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,stride):
        ctx.save_for_backward(x,w)
        ctx.stride=stride
        ctx.has_bias=b is not None
        return F.conv2d(x,w,b,stride)
    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        sy,sx=ctx.stride
        dx=db=None
        if ctx.needs_input_grad[0] or ctx.has_bias:
            mask=[ctx.needs_input_grad[0],False,ctx.has_bias]
            dx,_,db=torch.ops.aten.convolution_backward.default(g,x,w,[w.shape[0]] if ctx.has_bias else None,ctx.stride,[0,0],[1,1],False,[0,0],1,mask)
        act=x[:,:,::sy,::sx].permute(0,2,3,1).reshape(-1,x.shape[1])
        grad=g.permute(0,2,3,1).reshape(-1,w.shape[0])
        dw=(grad.T@act).reshape_as(w)
        return dx,dw,db,None

class Target(torch.nn.Module):
    def __init__(self,l):
        super().__init__()
        assert l.kernel_size==(1,1) and l.padding==(0,0) and l.groups==1 and l.dilation==(1,1)
        self.weight,self.bias,self.stride=l.weight,l.bias,l.stride
    def forward(self,x):return PointWeight.apply(x,self.weight,self.bias,self.stride)

def install(model,mode):
    if mode=='allconv':
        from act_conv import patch
        return patch(model)
    names=[n for n,v in model.named_modules() if isinstance(v,torch.nn.Conv2d) and v.kernel_size==(1,1) and (mode=='pointwise' or n=='model.encoder_img_feat_input_proj')]
    for n in names:model.set_submodule(n,Target(model.get_submodule(n)))
    return names
