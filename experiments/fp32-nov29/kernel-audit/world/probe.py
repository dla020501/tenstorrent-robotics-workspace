import copy,json,os,sys,torch,torch_xla
from pathlib import Path
from types import SimpleNamespace
import torch.nn.functional as F
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
root=Path(__file__).parent
sys.path.insert(0,'/workspace/workspace/humanoid-bench/tdmpc2')
from tdmpc2.common.layers import mlp,SimNorm
torch.set_num_threads(1);torch.manual_seed(1729)
dev=torch_xla.device();torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
block=mlp(38,[64,64],32,act=SimNorm(SimpleNamespace(simnorm_dim=8)))
z=torch.randn(32,32);actions=torch.randn(3,32,6);target=torch.rand(3,32,32).reshape(3,32,4,8).softmax(-1).reshape(3,32,32)
r=dict(pytorch=torch.__version__,xla=torch_xla.__version__,device=str(dev),logical_chip=os.environ['TT_VISIBLE_DEVICES'],scope='Seed 1729, actual author MLP(38,64,64,32) with LayerNorm/Mish/SimNorm, horizon three, batch 32, synthetic actions+latents and smooth L1 beta .1. Single update; no task episode.',comparisons={})
def save():
 p=root/'results.tmp';p.write_text(json.dumps(r,indent=2,allow_nan=False));p.replace(root/'results.json')
def flat(vals):return torch.cat([x.detach().cpu().reshape(-1) for x in vals])
def finite(a):
 a=a.detach().cpu();return dict(total=a.numel(),nan=int(a.isnan().sum()),posinf=int(a.isposinf().sum()),neginf=int(a.isneginf().sum()))
def compare(a,b):
 a=a.detach().cpu();b=b.detach().cpu();d=(a-b).abs();m=d.isfinite()
 return dict(cpu=finite(a),tt=finite(b),finite_mae=((d[m]/d[m].max()).mean()*d[m].max()).item() if m.any() and d[m].max()>0 else (0.0 if m.any() else None),finite_max=d[m].max().item() if m.any() else None)
def loss(m,d):
 x=z.to(d);ls=[]
 for i in range(3):
  x=m(torch.cat([x,actions[i].to(d)],-1));ls.append(F.smooth_l1_loss(x,target[i].to(d),beta=.1))
 return sum(ls)/3
cpu=copy.deepcopy(block);l=loss(cpu,'cpu');l.backward();cgrad=[p.grad.clone() for p in cpu.parameters()]
tt=copy.deepcopy(block).to(dev);lt=loss(tt,dev);lt.backward()
# Exact stable host snapshots before optimizer; keep original grads live for Adam.
tg=[p.grad.detach().cpu() for p in tt.parameters()]
r['stock_preoptimizer']=dict(loss_cpu=l.item(),loss_tt=lt.cpu().item(),before=compare(flat(cpu.parameters()),flat(tt.parameters())),grad_by_parameter={n:compare(c,g) for (n,p),c,g in zip(cpu.named_parameters(),cgrad,tg)},grad=compare(flat(cgrad),flat(tg)))
save();print('pre',r['stock_preoptimizer']['grad'],flush=True)
for label,backend,grads,kind in [('cpu_original','cpu',cgrad,'adam'),('tt_native_grad',dev,tg,'adam'),('tt_cpu_grad',dev,cgrad,'adam'),('tt_cpu_grad_sgd',dev,cgrad,'sgd'),('cpu_tt_grad','cpu',tg,'adam')]:
 m=copy.deepcopy(block).to(backend)
 for p,g in zip(m.parameters(),grads):p.grad=g.to(backend)
 opt=(torch.optim.Adam if kind=='adam' else torch.optim.SGD)(m.parameters(),lr=.001,foreach=False)
 opt.step();w=flat(m.parameters());a=r['comparisons'][label]=dict(weight=finite(w),delta_from_init=compare(flat(block.parameters()),w))
 if kind=='adam':
  for key in ('exp_avg','exp_avg_sq'):a[key]=finite(flat([state[key] for state in opt.state.values()]))
 save()
print('optimizers',[(k,s['weight']) for k,s in r['comparisons'].items()],flush=True)
def traces(m,state):
 layers=[]
 for i,b in enumerate(m):
  def record(key,inp,out):layers.append((str(i)+'.'+key,inp,out));return out
  x=record('linear',state,F.linear(state,b.weight,b.bias))
  y=record('layernorm',x,b.ln(x));state=record('mish' if i<2 else 'simnorm',y,F.mish(y,inplace=False) if i<2 else b.act(y))
 return layers
cf=traces(cpu,torch.cat([z,actions[0]],-1).requires_grad_());tf=traces(tt,torch.cat([z,actions[0]],-1).to(dev).requires_grad_())
u=torch.ones_like(cf[-1][2])/32
# A simplex sum has zero exact VJP, so use a nonconstant loss-derived upstream cotangent.
u=(cf[-1][2].detach()-target[0])/(32*32)
cv=torch.autograd.grad(cf[-1][2],tuple(o for n,q,o in cf),u)
r['first_step_layers']=[]
for i,((name,x,y),(_,_,ttout),outgrad) in enumerate(zip(cf,tf,cv)):
 b=tt[int(name[0])];a=x.detach().to(dev).requires_grad_()
 op=name.split('.')[1]
 out=F.linear(a,b.weight,b.bias) if op=='linear' else b.ln(a) if op=='layernorm' else F.mish(a,inplace=False) if op=='mish' else b.act(a)
 g=torch.autograd.grad(out,a,outgrad.detach().to(dev))[0]
 # Re-evaluate CPU op on isolated input to avoid retained graph dependencies.
 cb=cpu[int(name[0])];ca=x.detach().requires_grad_()
 cy=F.linear(ca,cb.weight,cb.bias) if op=='linear' else cb.ln(ca) if op=='layernorm' else F.mish(ca,inplace=False) if op=='mish' else cb.act(ca)
 cg=torch.autograd.grad(cy,ca,outgrad.detach())[0]
 item=dict(layer=name,cumulative_forward=compare(y,ttout),fixed_cpu_input_forward=compare(cy,out),fixed_cpu_input_and_cotangent_vjp=compare(cg,g))
 r['first_step_layers'].append(item);save()
r['fallback']=executed_fallback_ops();save();print('complete',flush=True)
