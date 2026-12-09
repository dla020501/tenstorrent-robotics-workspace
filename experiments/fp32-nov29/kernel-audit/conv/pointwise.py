"""Two forms of the real 1x1 weight derivative: XLA's image-sized conv and an explicit FP32 SFPU sum."""
from pathlib import Path
import sys,json,os,torch,torch_xla
import torch.nn.functional as F
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
R=Path(__file__).resolve().parent
layer=json.loads((R/'layers.json').read_text())['order'][0]
p=torch.load(R/'inputs'/(layer['name']+'.pt'),weights_only=True)
x=p['x'];g=p['dy'];w=p['w'].requires_grad_()
gold=torch.autograd.grad(F.conv2d(x,w),w,g)[0]
d=torch_xla.device();torch.set_num_threads(1);torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
arm=sys.argv[1];j=dict(kind=arm,cpu_l2=float(gold.norm()),framework_fallback=[])
def metrics(z,r):
 diff=z.to(torch.float32)-r.to(torch.float32)
 return dict(finite=bool(z.isfinite().all()),mae=float(diff.abs().mean()),max_abs=float(diff.abs().max()),rel_l2=float(diff.norm()/r.norm()),exact=int((z.view(torch.int32)==r.view(torch.int32)).sum()),n=z.numel())
def pair(z):
 k=z.shape[1]
 if k==1:return z[:,0]
 n=1<<(k.bit_length()-1)
 if n<k:return pair(z[:,:n])+pair(z[:,n:])
 y=z.reshape(z.shape[0],k//2,2,z.shape[2]);return pair(y[:,:,0]+y[:,:,1])
try:
 if arm=='equivalent':
  ref=F.conv2d(x.transpose(0,1),g.transpose(0,1)).transpose(0,1)
  j['same_cpu_dxw']=metrics(ref,gold)
  y=F.conv2d(x.transpose(0,1).contiguous().to(d),g.transpose(0,1).contiguous().to(d)).transpose(0,1)
  (R/'traces'/f'{arm}.mlir').write_text(xm.get_stablehlo([y]));out=y.cpu()
 else:
  a=g[0].reshape(512,-1).contiguous(); b=x[0].reshape(512,-1).T.contiguous()
  res=[];expected=[]
  for i in range(0,512,64):
   row=[];ref=[]
   for j2 in range(0,512,64):
    ac=a[i:i+64].contiguous();bc=b[:,j2:j2+64].contiguous()
    y=pair(ac.to(d).unsqueeze(-1)*bc.to(d).unsqueeze(0))
    if i==0 and j2==0:
     hlo=xm.get_stablehlo([y]);assert all(s not in hlo for s in ['stablehlo.dot','stablehlo.reduce','stablehlo.convolution','bf16','f16','f64','stablehlo.custom_call'])
     (R/'traces'/f'{arm}.mlir').write_text(hlo)
    row.append(y.cpu());ref.append(pair(ac.unsqueeze(-1)*bc.unsqueeze(0)))
   res.append(torch.cat(row,1));expected.append(torch.cat(ref,1))
  out=torch.cat(res)[:,:,None,None];expected=torch.cat(expected)[:,:,None,None];j['npu_vs_identical_cpu_tree']=metrics(out,expected)
 j['npu_vs_torch_cpu_backward']=metrics(out,gold);j['success']=True
except Exception as e:j['success']=False;j['error']=repr(e)
j['framework_fallback']=executed_fallback_ops();(R/'traces'/f'{arm}.json').write_text(json.dumps(j,indent=2)+'\n');print('RESULT',arm,j,flush=True)
