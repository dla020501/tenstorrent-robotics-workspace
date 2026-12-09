"""Export the untouched full original JAX loss for the TT plugin's JAX runtime without changing any model operators."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import jax
from flax import nnx
from flax.traverse_util import unflatten_dict
from jax.interpreters import mlir
from openpi.models import model
root=Path(__file__).parent
# Reuse the exact source and observation preparation for the completed upstream run.
p=root/'jax_model.py';ctx={'__file__':str(p)}
sys.argv=['jax_model.py','export'];exec(compile(p.read_text().split('try:\n cpu=')[0],str(p),'exec'),ctx)
cfg,obs,actions=ctx['inputs']()
stored=json.loads((root/'host-params/manifest.json').read_text())
flat={tuple(path):np.load(root/'host-params'/file,mmap_mode='r').view(np.dtype(dtype)) for path,file,dtype,sha in stored}
policy=cfg.load(unflatten_dict(flat));graph,state=nnx.split(policy)
# Prepare precisely the same three random draws with the pinned author JAX runtime on CPU.
from openpi.models.pi0 import Pi0, make_attn_mask
import inspect,jax.numpy as jnp
pre,noise_key,time_key=jax.random.split(jax.random.PRNGKey(1007),3)
obs=model.preprocess_observation(pre,obs,train=False)
noise=jax.random.normal(noise_key,actions.shape)
time=jax.random.beta(time_key,1.5,1,actions.shape[:-2])*0.999+0.001
# Execute the remainder of the pinned author method verbatim. No replacement of any learned layer.
source=inspect.getsource(Pi0.compute_loss)
tail=source[source.index("        time_expanded ="):]
exec("def learned(self,observation,actions,noise,time):\n"+tail,globals())
arrays,tree=jax.tree.flatten((state,obs,actions,noise,time))
def call(*leaves):
 s,o,a,n,t=jax.tree.unflatten(tree,leaves)
 return learned(nnx.merge(graph,s),o,a,n,t)
lower=jax.jit(call).lower(*arrays);module=lower.compiler_ir(dialect='stablehlo')
(root/'pi0-host-rng.mlirbc').write_bytes(mlir.module_to_bytecode(module))
by_sha={sha:(file,dtype) for path,file,dtype,sha in stored};inputs=[]
for i,x in enumerate(arrays):
 if i not in lower._lowering.compile_args["kept_var_idx"]:continue
 a=np.asarray(x);sha=hashlib.sha256(a.tobytes()).hexdigest()
 if sha in by_sha:file,dtype=by_sha[sha];name='host-params/'+file
 else:
  name=f'host-rng-input-{i}.npy';np.save(root/name,a);dtype=str(a.dtype)
 inputs.append(dict(path=name,dtype=dtype,sha256=sha))
(root/'pi0-host-rng-inputs.json').write_text(json.dumps(inputs,indent=2));print(len(inputs),'graph inputs, original source',len((root/'pi0-host-rng.mlirbc').read_bytes()))
