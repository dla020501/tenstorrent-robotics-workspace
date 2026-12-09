"""Compile the unmodified openpi JAX program exported by its pinned JAX frontend; use identical bytecode on both backends."""
from pathlib import Path
import hashlib,json,sys,traceback
import jax,numpy as np
from jaxlib import xla_client as xc
root=Path(__file__).parent;arm=sys.argv[1];blob=(root/'pi0-sampler.mlirbc').read_bytes()
r=dict(arm=arm,graph_sha256=hashlib.sha256(blob).hexdigest(),jax=jax.__version__,scope='Whole original sample_actions, exact state-0 first camera observation, same one-step weights, ten author steps, unchanged graph and original JAX RNG. CPU and TT receive byte-identical StableHLO.')
def save():(root/(arm+'.json')).write_text(json.dumps(r,indent=2))
try:
 kind='tt' if arm.endswith('-tt') else 'cpu';r['stage']='initialize device';save();dev=jax.devices(kind)[0];r['device']=str(dev)
 if kind=='tt':
  sys.path.insert(0,str(root.parent/'heads'));from hardware import attest_worker
  w=root/('graph-sample-device-'+str(dev.id)+'-'+str(__import__('os').environ.get('EXPECT_NODE','5')));w.mkdir(exist_ok=True);attest_worker(w);r['hardware']=json.loads((w/'hardware.json').read_text())
 r['stage']='compile full unchanged StableHLO';save()
 ex=dev.client.compile_and_load(blob,[dev],xc.CompileOptions())
 r['stage']='input transfer';save();args=[]
 for row in json.loads((root/'pi0-sampler-inputs.json').read_text()):
  arr=np.load(root/row['path'],mmap_mode='r').view(np.dtype(row['dtype']))
  assert hashlib.sha256(arr.tobytes()).hexdigest()==row['sha256']
  args.append(jax.device_put(arr,dev))
 r['stage']='execute full unchanged StableHLO';save()
 out=np.asarray(ex.execute(args)[0]);np.save(root/(arm+'-output.npy'),out);r.update(stage='complete',output_mean=float(out.mean()),shape=list(out.shape),finite=int(np.isfinite(out).sum()),total=int(out.size));save()
except Exception as e:r.update(error=str(e)[:3500],error_type=type(e).__name__);save();traceback.print_exc();sys.exit(1)
