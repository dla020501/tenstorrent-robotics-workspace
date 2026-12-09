"""Run the original Physical Intelligence pi0_libero JAX training loss on an actual LIBERO frame."""
from pathlib import Path
import hashlib,json,os,sys,subprocess,traceback
import h5py,numpy as np
import jax,jax.numpy as jnp
from flax import nnx
import flax
from PIL import Image
import sentencepiece as sp
from openpi.models import model,pi0_config
root=Path(__file__).parent; arm=sys.argv[1]
report=dict(arm=arm,jax=jax.__version__,flax=flax.__version__,checkpoint='gs://openpi-assets/checkpoints/pi0_libero',source='https://github.com/Physical-Intelligence/openpi',commit=subprocess.check_output(['git','-C','/data/s2/minseok/vla7/src/openpi','rev-parse','HEAD'],text=True).strip(),task='LIBERO Object soup into basket; demo 8 frame 24, 50 following actions; checkpoint-native BF16 model, original Pi0.compute_loss, train=False (fixed augmentation), rng=1007')
def save(): (root/(arm+'.json')).write_text(json.dumps(report,indent=2))
def inputs():
 cfg=pi0_config.Pi0Config()
 stats=json.loads((root/'checkpoint/assets/physical-intelligence/libero/norm_stats.json').read_text())['norm_stats']
 p=next(Path('/data/libero/libero_object').glob('*alphabet*'))
 with h5py.File(p) as f:
  d=f['data/demo_8'];o=d['obs'];t=24
  st=np.r_[o['ee_states'][t],o['gripper_states'][t]].astype(np.float32); act=d['actions'][t:t+cfg.action_horizon].astype(np.float32)
  cams={k:np.asarray(Image.fromarray(o[name][t][::-1,::-1]).resize((224,224),Image.Resampling.BILINEAR))[None] for k,name in [('base_0_rgb','agentview_rgb'),('left_wrist_0_rgb','eye_in_hand_rgb')]}
 cams['right_wrist_0_rgb']=np.zeros_like(cams['base_0_rgb'])
 # Compatibility conversion for the released pi0_libero config with extra_delta_transform=True.
 act[:,:6]-=st[None,:6]
 def norm(v,k):
  n=v.shape[-1];s=stats[k];x=(v-np.array(s['mean'][:n],np.float32))/(np.array(s['std'][:n],np.float32)+np.float32(1.e-6))
  return np.pad(x,[(0,0)]*(x.ndim-1)+[(0,cfg.action_dim-n)])
 tokenizer=sp.SentencePieceProcessor(model_file='/data/s2/minseok/vla7/tokens/pi0/tokenizer.model')
 ids=tokenizer.encode(p.stem.removesuffix('_demo').replace('_',' '),add_bos=True)+tokenizer.encode('\n')
 tok=np.zeros((1,cfg.max_token_len),np.int32);tok[0,:len(ids)]=ids; mask=np.arange(cfg.max_token_len)[None,:]<len(ids)
 obs=model.Observation.from_dict(dict(image=cams,image_mask={k:np.array([k!='right_wrist_0_rgb']) for k in cams},state=norm(st,'state')[None],tokenized_prompt=tok,tokenized_prompt_mask=mask))
 return cfg,obs,norm(act,'actions')[None]
try:
 cpu=jax.devices('cpu')[0]
 with jax.default_device(cpu):
  cfg,ob,act=inputs()
  report['input_sha']=hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in jax.tree.leaves((ob,act)))).hexdigest()
  report['stage']='restore released checkpoint';save()
  if arm=='jax-cpu':
   params=model.restore_params(root/'checkpoint/params',restore_type=np.ndarray)
  else:
   from flax.traverse_util import unflatten_dict
   store=root/'host-params';flat={}
   for path,file,dtype,sha in json.loads((store/'manifest.json').read_text()):
    val=np.load(store/file,mmap_mode='r').view(np.dtype(dtype))
    assert hashlib.sha256(val.tobytes()).hexdigest()==sha
    flat[tuple(path)]=val
   params=unflatten_dict(flat)
   report['host_loader']='Same author checkpoint restored once with pinned Orbax 0.11.13; each input weight verified by SHA-256. Native TT stack uses Orbax 0.11.24. No change to the model/loss method.'
  report['parameters']=sum(v.size for v in jax.tree.leaves(params));policy=cfg.load(params);del params
  graph,state=nnx.split(policy);key=jax.random.key(1007)
  report['stage']='initialize requested device';save()
  dev=jax.devices('tt' if arm=='jax-tt' else 'cpu')[0];report['device']=str(dev)
  if arm=='jax-tt':
   from pathlib import Path
   sys.path.insert(0,str(root.parents[1]/'demo'))
   from hardware import attest_worker
   attest_worker(root);report['device_pcie']=json.loads((root/'hardware.json').read_text())
  leaves,treedef=jax.tree.flatten(ob)
  def forward(state,leaves,act,key):return nnx.merge(graph,state).compute_loss(key,jax.tree.unflatten(treedef,leaves),act,train=False)
  report['stage']='lower native full-model JAX graph';save()
  compiled=jax.jit(forward,device=dev).lower(state,leaves,act,key)
  report['stage']='compile native full-model JAX graph';save()
  f=compiled.compile()
  report['stage']='execute native loss on requested device';save()
  a=np.asarray(f(state,leaves,act,key));report.update(stage='complete',loss=float(a.mean()),shape=list(a.shape),finite=int(np.isfinite(a).sum()),total=int(a.size));save()
  if arm=='jax-cpu':
   # Separate instrumented call only to capture the actual last-layer input and target for the port check.
   def capture(state,leaves,act,key):
    ob=jax.tree.unflatten(treedef,leaves)
    m=nnx.merge(graph,state);layer=m.action_out_proj;seen=[]
    def tap(x):
     out=layer(x);seen.extend([x,out]);return out
    m.action_out_proj=tap
    loss=m.compute_loss(key,ob,act,train=False)
    _,noise_rng,_=jax.random.split(key,3)
    return loss,seen[0],seen[1],jax.random.normal(noise_rng,act.shape)-act
   out,x,y,tar=jax.jit(capture)(state,leaves,act,key)
   assert np.allclose(np.asarray(out),a,atol=5e-5,rtol=5e-5)
   np.savez(root/'jax-feature.npz',x=np.asarray(x).astype(np.float32),y=np.asarray(y).astype(np.float32),target=np.asarray(tar),w=np.asarray(policy.action_out_proj.kernel.value).astype(np.float32),b=np.asarray(policy.action_out_proj.bias.value).astype(np.float32))
   report['captured_head_shape']=list(x.shape);save()
except Exception as exc:
 report.update(error_type=type(exc).__name__,error=str(exc)[:3500]);save();traceback.print_exc();sys.exit(1)
