"""CPU-only cross-check of the original PyTorch calls on every real input shipped in the bundle."""
from pathlib import Path
import json
import torch
import torch.nn.functional as F

def main():
    root=Path(__file__).resolve().parent
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    p=torch.load(root/'inputs/layernorm.pt',map_location='cpu',weights_only=True)
    y=F.layer_norm(p['x'],(p['x'].shape[-1],),p['w'],p['b'],p['eps'])
    assert y.shape==(102,1,512) and torch.isfinite(y).all()
    c=torch.load(root/'inputs/conv.pt',map_location='cpu',weights_only=True)
    w=c['w'].requires_grad_()
    prediction=F.conv2d(c['x'],w,c['b'],c['stride'],c['pad'],c['dilation'],c['groups'])
    dw=torch.autograd.grad(prediction,w,c['dy'])[0]
    assert torch.isfinite(dw).all()
    print('ACT: norm finite',int(y.isfinite().sum()),'image projection dw finite',int(dw.isfinite().sum()),'dw L2',float(dw.norm()))
    for label in ['diffusion','flow']:
        p=torch.load(root/'inputs'/(label+'.pt'),map_location='cpu',weights_only=True)
        w=p['w'].requires_grad_();b=p['b'].requires_grad_()
        preds=[F.conv1d(r['x'],w,b) for r in p['records']]
        delta=max(float((candidate.detach()-r['expected_y']).abs().max()) for candidate,r in zip(preds,p['records']))
        wg,bg=torch.autograd.grad(preds,(w,b),[r['dy'] for r in p['records']])
        torch.testing.assert_close(wg,p['dw'],rtol=1e-5,atol=1e-7)
        torch.testing.assert_close(bg,p['db'],rtol=1e-5,atol=1e-7)
        print(label, 'native output max error vs author capture',delta,'dW max error',float((wg-p['dw']).abs().max()))
if __name__=='__main__':main()
