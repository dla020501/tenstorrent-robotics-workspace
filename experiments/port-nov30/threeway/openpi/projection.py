"""One SGD step on the original JAX pi0 action readout or its explicit FP32 pairwise TT implementation."""
from pathlib import Path
import json,sys,hashlib,traceback
import numpy as np
import jax, jax.numpy as jnp
from flax import nnx
root=Path(__file__).parent
arm=sys.argv[1];r=dict(arm=arm,jax=jax.__version__,scope='Last action readout, original openpi full-model cached activation, fixed noise and target recorded in jax_model.py; default FP32 head/SGD, all other parameters fixed.')
def save():(root/(arm+'.json')).write_text(json.dumps(r,indent=2))
try:
 data=np.load(root/'jax-feature.npz');dev=jax.devices('cpu' if arm.endswith('cpu') else 'tt')[0]
 r['device']=str(dev);r['x_shape']=list(data['x'].shape)
 if not arm.endswith('cpu'):
  sys.path.insert(0,str(root.parent/'heads'));from hardware import attest_worker
  hwdir=root/(arm+'-device-'+str(__import__('os').environ.get('EXPECT_NODE','5')));hwdir.mkdir(exist_ok=True)
  jax.device_put(np.ones((1,),np.float32),dev).block_until_ready()
  attest_worker(hwdir);r['hardware']=json.loads((hwdir/'hardware.json').read_text())
 with jax.default_device(dev):
  layer=nnx.Linear(1024,32,rngs=nnx.Rngs(0))
  graph,ls=nnx.split(layer)
  x,w,b,target=[jax.device_put(data[k],dev) for k in ['x','w','b','target']]
  def predict(w,b,x):
   if arm!='proj-ported-tt':
    local=nnx.Linear(1024,32,kernel_init=lambda *args, **kw:w,bias_init=lambda *args, **kw:b,rngs=nnx.Rngs(0))
    return local(x)
   val=x[...,None]*w
   while val.shape[-2]>1:
    val=val.reshape(*val.shape[:-2],val.shape[-2]//2,2,val.shape[-1])
    val=val[...,0,:]+val[...,1,:]
   return val[...,0,:]+b
  def train(w,b,x,target):
   def loss(w,b):
    y=predict(w,b,x)
    return jnp.mean((y-target)**2),y
   (m,y),(g,h)=jax.value_and_grad(loss,argnums=(0,1),has_aux=True)(w,b)
   return m,y,g,w-1.e-5*g,b-1.e-5*h
  r['stage']='compile and run matched loss gradient and SGD';save()
  m,y,g,w1,b1=map(np.asarray,jax.jit(train)(w,b,x,target))
  np.savez(root/(arm+'.npz'),y=y,dw=g,w=w1,b=b1)
  r.update(stage='complete',loss=float(m),original_cpu_output_max=float(abs(y-data['y']).max()),grad_finite=int(np.isfinite(g).sum()),grad_total=g.size,updated=int(np.count_nonzero(w1!=data['w'])),source_weights_sha256=hashlib.sha256(data['w'].tobytes()+data['b'].tobytes()).hexdigest());save()
except Exception as e:r.update(error=str(e)[:2300],error_type=type(e).__name__);save();traceback.print_exc();sys.exit(1)
