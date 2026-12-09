"""One full pretrained policy prediction with the original author class and a matched input. Torch CPU/stock XLA vs hybrid port."""
import hashlib,json,os,sys,types,time,traceback,fcntl
from pathlib import Path
import torch, numpy as np, h5py
from torch import nn
root=Path(__file__).parent;demo=root.parents[1]/'demo';sys.path.insert(0,str(demo));sys.path.insert(0,str(root))
name,arm=sys.argv[1:];source=demo/(name+'.py');r=dict(model=name,arm=arm,scope='Full eager original model predict_action at a single real LIBERO observation; only placement of tensors or the final projection differs. Raw checkpoint initially, no new learning.',torch=torch.__version__);output=root/(name+'-policy-'+arm+'.json')
def save():output.write_text(json.dumps(r,indent=2))
try:
 code=source.read_text();prefix=code.split('class Last(nn.Module):' if name=='merge_tall' else 'class Dense(TTLinear):')[0]
 act='def norm('+code.split('def norm(',1)[1].split("p=next(Path('/data/libero")[0].split('initial={')[0]
 # The shared harness keeps tokenization/camera preprocessing on CPU, placing the model inputs at the caller boundary.
 act=act.replace("with torch.no_grad(): a,_=net.predict_action(**args,pixel_values=pixels,", "args={k:v.to(net_device) for k,v in args.items()};pixels=pixels.to(net_device)\n    with torch.no_grad(): a,_=net.predict_action(**args,pixel_values=pixels,")
 ctx={'__file__':str(source)};r['stage']='load original checkpoint';save()
 exec(compile(prefix+'\n'+act,str(source),'exec'),ctx)
 head,net,prop=ctx['head'],ctx['net'],ctx['prop']
 assert type(head.model.fc2)==nn.Linear
 r.update(parameters=sum(p.numel() for m in [head,net,prop] for p in m.parameters()),head_sha256=hashlib.sha256(head.model.fc2.weight.detach().numpy().tobytes()).hexdigest())
 if arm!='author-cpu':
  lock=open('/tmp/ttrl-locks/chip'+os.environ['TT_VISIBLE_DEVICES']+'.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
 if arm=='native-tt':
  import torch_xla
  from torch_xla.debug.metrics import executed_fallback_ops
  from hardware import attest_worker
  ctx['net_device']=torch_xla.device()
  attest_worker(Path(os.environ['FP32_RUN']));r['hardware']=json.loads((Path(os.environ['FP32_RUN'])/'hardware.json').read_text())
  r['stage']='move complete native policy to device';save()
  for m in [head,net,prop]:m.to(ctx['net_device'])
 else:
  ctx['net_device']=torch.device('cpu')
  if arm=='skill-tt':head.model.fc2=ctx['TTLinear'](head.model.fc2,ctx['be'])
 file=next(Path('/data/libero/libero_object').glob('*alphabet*'))
 with h5py.File(file) as f:
  d=f['data/demo_8'];o=d['obs'];t=24;s=np.r_[o['ee_states'][t],o['gripper_states'][t]]
  im=o['agentview_rgb'][t][::-1,::-1];wr=o['eye_in_hand_rgb'][t][::-1,::-1]
  r['observation_sha256']=hashlib.sha256(im.tobytes()+wr.tobytes()+s.tobytes()).hexdigest();r['stage']='original .predict_action, image and text to actions';save()
  v=ctx['action'](file.stem.removesuffix('_demo').replace('_',' '),im,wr,s)
 r.update(stage='complete',finite=bool(np.isfinite(v).all()),action=v.tolist())
 if arm=='skill-tt':
  ctx['be'].close();r['hardware']=json.loads((Path(os.environ['FP32_RUN'])/'hardware.json').read_text())
 if arm=='native-tt':r['fallback']=executed_fallback_ops()
 save()
except Exception as e:
 r.update(error_type=type(e).__name__,error=str(e)[:3100]);save();traceback.print_exc();sys.exit(1)
