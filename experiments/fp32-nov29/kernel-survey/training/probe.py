"""Real Blackhole TTNN backward operation probes with CPU autograd references on shared typed inputs."""
from pathlib import Path
import torch,ttnn,os,sys,json,importlib.util,importlib.metadata
from torch.nn import functional as F
base=Path(__file__).resolve().parent;tag=sys.argv[1];report={}
def save():
 p=base/(tag+'.tmp');p.write_text(json.dumps(report,indent=2,allow_nan=False));p.replace(base/(tag+'.json'))
def stat(ref,out):
 ref,out=ref.detach().float().reshape(-1),out.detach().float().reshape(-1);assert ref.shape==out.shape
 diff=(ref-out).abs();finite=diff.isfinite();return dict(components=out.numel(),device_nonfinite=int((~out.isfinite()).sum()),cpu_nonfinite=int((~ref.isfinite()).sum()),mismatched=int((ref!=out).sum()),mae_finite=diff[finite].mean().item() if finite.any() else None,max_abs_finite=diff[finite].max().item() if finite.any() else None,tt_first8=out[:8].nan_to_num().tolist(),reference_first8=ref[:8].tolist())
def attempt(name,fn):
 try: report['runs'][name]={'status':'executed',**fn()}
 except Exception as ex:report['runs'][name]={'status':'exception','exception_type':type(ex).__name__,'error':str(ex).split('backtrace:')[0][:850]}
 print(name,report['runs'][name],flush=True);save()
def tensor(x,dt=None,layout=None):
 return ttnn.from_torch(x,dtype=dt or ttnn.bfloat16,layout=layout or ttnn.TILE_LAYOUT,device=device)
def pull(z):return ttnn.to_torch(z).detach().float()
def emb(dt,seq):
 idx=(torch.arange(seq)%8).reshape(1,seq);w=torch.arange(64*32).float().reshape(64,32).requires_grad_()
 signs=((torch.arange(seq*32).reshape(seq,32)%7)-3).float()/4
 g=signs.reshape(1,1,seq,32)
 F.embedding(idx,w).backward(g.reshape(1,seq,32))
 val=ttnn.embedding_bw(tensor(idx,ttnn.uint32,ttnn.ROW_MAJOR_LAYOUT),tensor(w.detach()),tensor(g,dt),dtype=dt)
 return stat(w.grad,pull(val))
def norm(zero):
 data=torch.zeros((1,1,32,32));data[:,:,0::2,:4]=torch.tensor([1.,2.,2.,0.])
 if not zero:data[:,:,1::2,:4]=torch.tensor([1.,2.,2.,0.])
 x=data.requires_grad_();norm=torch.linalg.vector_norm(x,ord=2,dim=3,keepdim=True);gy=torch.ones_like(norm);norm.backward(gy)
 tt=ttnn.operations.moreh.norm_backward(tensor(x.detach()),tensor(norm.detach()),tensor(gy),p=2.,dim=3,keepdim=True)
 val=pull(tt);return {'all':stat(x.grad,val),'odd_rows':stat(x.grad[:,:,1::2],val[:,:,1::2]),'even_rows':stat(x.grad[:,:,0::2],val[:,:,0::2])}
def clamp(both_tensor):
 x=torch.linspace(-2.,2.,32).repeat(32,1).to(torch.bfloat16).float();x.requires_grad_();gy=torch.ones_like(x);lo=torch.full_like(x,-1);hi=torch.full_like(x,1)
 x.clamp(min=lo,max=hi).backward(gy)
 op=ttnn.clamp_bw(tensor(gy),tensor(x.detach()),min=tensor(lo) if both_tensor else -1.,max=tensor(hi) if both_tensor else 1.)
 return stat(x.grad,pull(op[0]))
def powzero(exponent):
 x=torch.zeros((32,32));x[:,::2]=1.;x.requires_grad_();grad=torch.ones_like(x);x.pow(exponent).backward(grad)
 op=ttnn.pow_bw(tensor(grad),tensor(x.detach()),float(exponent));return stat(x.grad,pull(op[0]))
report=dict(stack=tag,module=ttnn.__file__,ttnn_package=importlib.metadata.version('ttnn'),torch=torch.__version__,chip=int(os.environ['TT_VISIBLE_DEVICES']),ttml_importable=bool(importlib.util.find_spec('ttml')),attention_exports=[s for s in dir(ttnn.transformer) if 'attention' in s],runs={});save()
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
try:
 attempt('embedding_bf16_len32',lambda:emb(ttnn.bfloat16,32))
 attempt('embedding_fp32_len32',lambda:emb(ttnn.float32,32))
 attempt('embedding_bf16_len16',lambda:emb(ttnn.bfloat16,16))
 attempt('p2_norm_bw_nonzero_control',lambda:norm(False))
 attempt('p2_norm_bw_zero_rows',lambda:norm(True))
 attempt('clamp_bw_scalar_bounds',lambda:clamp(False))
 attempt('clamp_bw_tensor_bounds',lambda:clamp(True))
 attempt('pow_bw_exp1_zeros',lambda:powzero(1))
 attempt('pow_bw_exp2_zeros',lambda:powzero(2))
finally:
 ttnn.close_mesh_device(device)
