"""Keep native convolution forward; compute its gradients as strided patches and matrix products."""
import torch
import torch.nn.functional as F

class ConvPatchGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,stride,padding):
        ctx.save_for_backward(x,w)
        ctx.geometry=(stride,padding)
        return F.conv2d(x,w,b,stride=stride,padding=padding)

    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        (sy,sx),(py,px)=ctx.geometry
        n,cin,hin,win=x.shape
        cout,_,kh,kw=w.shape
        ho,wo=g.shape[-2:]
        gg=g.permute(0,2,3,1).reshape(-1,cout)
        padded=F.pad(x,(px,px,py,py))
        gw=[];gx=None
        for ky in range(kh):
            for kx in range(kw):
                patch=padded[:,:,ky:ky+sy*ho:sy,kx:kx+sx*wo:sx].permute(0,2,3,1)
                gw.append(gg.T@patch.reshape(-1,cin))
                if ctx.needs_input_grad[0]:
                    v=(gg@w[:,:,ky,kx]).reshape(n,ho,wo,cin).permute(0,3,1,2)
                    if sx>1:
                        v=F.pad(v.unsqueeze(-1),(0,sx-1)).reshape(n,cin,ho,wo*sx)[:,:,:,:1+sx*(wo-1)]
                    if sy>1:
                        v=F.pad(v.unsqueeze(-2),(0,0,0,sy-1)).reshape(n,cin,ho*sy,v.shape[-1])[:,:,:1+sy*(ho-1)]
                    contribution=F.pad(v,(kx,win+2*px-v.shape[-1]-kx,ky,hin+2*py-v.shape[-2]-ky))
                    gx=contribution if gx is None else gx+contribution
        if gx is not None:gx=gx[:,:,py:py+hin,px:px+win]
        gb=gg.sum(0) if ctx.needs_input_grad[2] else None
        return gx,torch.stack(gw,-1).reshape(cout,cin,kh,kw),gb,None,None

class Conv(torch.nn.Module):
    def __init__(self,layer):
        super().__init__()
        assert layer.groups==1 and layer.dilation==(1,1) and layer.padding_mode=='zeros'
        self.weight,self.bias,self.stride,self.padding=layer.weight,layer.bias,layer.stride,layer.padding
    def forward(self,x):return ConvPatchGrad.apply(x,self.weight,self.bias,self.stride,self.padding)

def patch(model):
    names=[n for n,v in model.named_modules() if isinstance(v,torch.nn.Conv2d)]
    for name in names:model.set_submodule(name,Conv(model.get_submodule(name)))
    return names

if __name__=='__main__':
    torch.manual_seed(7)
    for kernel,stride,hw in [(1,1,(8,7)),(3,2,(8,7)),(3,1,(5,4)),(7,2,(13,16))]:
        x=torch.randn(2,3,*hw,requires_grad=True)
        w=torch.randn(4,3,kernel,kernel,requires_grad=True)
        b=torch.randn(4,requires_grad=True)
        y=F.conv2d(x,w,b,stride,kernel//2);g=torch.randn_like(y)
        ref=torch.autograd.grad(y,(x,w,b),g)
        other=ConvPatchGrad.apply(x,w,b,(stride,)*2,(kernel//2,)*2)
        cand=torch.autograd.grad(other,(x,w,b),g)
        for t,u in zip(ref,cand):torch.testing.assert_close(t,u,atol=2e-5,rtol=1e-5)
        print('checked',kernel,stride,hw,[float((t-u).abs().max()) for t,u in zip(ref,cand)])
