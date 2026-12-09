"""Run the predeclared 128-step FP32 residual-head experiment on identical real windows."""
import json,sys,os,hashlib
from pathlib import Path
import numpy as np,torch
root=Path(__file__).resolve().parent
mode=sys.argv[1];raw=root/'generated/octo-extended-inputs.npz'
dataset=np.load(raw);meta=json.loads((root/'results/octo-extended-inputs.json').read_text());assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta['dataset_sha256']
torch.set_num_threads(2)
if mode=='tt':
 import torch_xla
 from torch_xla.core import xla_model as xm
 from torch_xla.debug.metrics import executed_fallback_ops
 torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
 device=torch_xla.device()
else:device=torch.device('cpu')
x,base,target=[torch.from_numpy(dataset[k]) for k in ('features','baseline','target')]
assert all(v.dtype==torch.float32 for v in [x,base,target])
assert set(row['demo'] for row in meta['index'] if row['split']=='train').isdisjoint(row['demo'] for row in meta['index'] if row['split']=='holdout')
train_size=sum(r['split']=='train' for r in meta['index'])
batch=6;updates=128;lr=.01;seed=291130
rng=np.random.default_rng(seed);indices=np.concatenate([rng.permutation(train_size) for _ in range(13)]).reshape(-1,batch)[:updates]
def tree_add(v,axis):
 v=v.movedim(axis,-1)
 length=v.shape[-1];total=1<<(length-1).bit_length()
 if total!=length:v=torch.nn.functional.pad(v,(0,total-length))
 while v.shape[-1]>1:
  v=v[...,0::2]+v[...,1::2]
 return v[...,0]
def dot(x,w):
 return tree_add(x[:,None,:]*w[None,:,:],2)
def update(x,a,y,w,b):
 diff=a+dot(x,w)+b-y
 err=diff*(2./(batch*w.shape[0]))
 dw=tree_add(err[:,:,None]*x[:,None,:],0)
 db=tree_add(err,0)
 return w-lr*dw,b-lr*db
def score(weights,bias):
 v=base+dot(x,weights)+bias-target
 row_loss=v.square().mean(1,dtype=torch.float32).numpy()
 ans={}
 for s in ('train','holdout'):
  ids=sorted(set(r['demo'] for r in meta['index'] if r['split']==s))
  per_demo=[float(np.mean([val for val,r in zip(row_loss,meta['index']) if r['demo']==d],dtype='float64')) for d in ids]
  ans[s]=dict(mse=float(np.mean(per_demo)),demo=ids,per_demo_mse=per_demo)
 return ans
w=torch.zeros(target.shape[1],x.shape[1],dtype=torch.float32,device=device)
b=torch.zeros(target.shape[1],dtype=torch.float32,device=device)
res=dict(model='Octo-Small',device=mode,parameters=w.numel()+b.numel(),head='RMS-normalized last projection feature, learned six-axis residual per horizon step. Frozen published Octo backbone; gripper unchanged.',lr=lr,minibatch=batch,updates=updates,order_seed=seed,train_demos=10,holdout_demos=10,windows_per_demo=6,split_sha256=meta['dataset_sha256'],order_sha256=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),optimizer='FP32 minibatch SGD with analytic MSE gradients. Forward, weight/bias gradients and update on designated device. Mini-batch selection, data upload, checkpoint scores on CPU.',curve={'0':score(w.cpu(),b.cpu())})
outfile=root/'results'/f'octo-extended-{mode}.json'
for step,ix in enumerate(indices,start=1):
 xx,aa,yy=[v[ix].to(device) for v in (x,base,target)]
 w,b=update(xx,aa,yy,w,b)
 if mode=='tt':
  if step==1:
   hlo=xm.get_stablehlo([w,b])
   assert 'f32' in hlo and all(t not in hlo for t in ('stablehlo.dot','bf16','f64','stablehlo.custom_call'))
   (root/'generated/octo-extended-update.mlir').write_text(hlo)
  torch_xla.sync(wait=True)
 if step in (2,8,32,64,128):
  wc,bc=w.cpu(),b.cpu();assert torch.isfinite(wc).all() and torch.isfinite(bc).all()
  res['curve'][str(step)]=score(wc,bc);outfile.write_text(json.dumps(res,indent=2));print(step,res['curve'][str(step)]['holdout']['mse'],flush=True)
if mode=='tt':
 opened=set()
 for f in Path('/proc/self/fd').glob('*'):
  try:
   name=os.readlink(f)
   if name.startswith('/dev/tenstorrent/'):opened.add(name)
  except FileNotFoundError:pass
 node=Path('/dev/tenstorrent/29');s=node.stat();pci=(Path('/sys/dev/char')/f'{os.major(s.st_rdev)}:{os.minor(s.st_rdev)}'/'device').resolve()
 links=[dict(bdf=q.name,width=(q/'current_link_width').read_text().strip(),speed=(q/'current_link_speed').read_text().strip()) for q in (pci,pci.parent)]
 assert opened=={str(node)} and all(q['width']=='8' and q['speed'].startswith('32') for q in links)
 res.update(fallback=list(executed_fallback_ops()),selector=os.environ['TT_VISIBLE_DEVICES'],device_fds=sorted(opened),links=links)
 assert not res['fallback']
torch.save({'weight':wc,'bias':bc},root/'generated'/f'octo-extended-{mode}.pt')
res['changed_weights']=int(wc.count_nonzero()+bc.count_nonzero())
res['weights_sha256']=hashlib.sha256(wc.numpy().tobytes()+bc.numpy().tobytes()).hexdigest()
outfile.write_text(json.dumps(res,indent=2))
