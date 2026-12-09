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
arrays,tree=jax.tree.flatten((state,obs,actions,jax.random.PRNGKey(1007)))
def call(*leaves):
 s,o,a,k=jax.tree.unflatten(tree,leaves)
 return nnx.merge(graph,s).compute_loss(k,o,a,train=False)
lower=jax.jit(call).lower(*arrays);module=lower.compiler_ir(dialect='stablehlo')
(root/'pi0-full.mlirbc').write_bytes(mlir.module_to_bytecode(module))
by_sha={sha:(file,dtype) for path,file,dtype,sha in stored};inputs=[]
for i,x in enumerate(arrays):
 if i not in lower._lowering.compile_args["kept_var_idx"]:continue
 a=np.asarray(x);sha=hashlib.sha256(a.tobytes()).hexdigest()
 if sha in by_sha:file,dtype=by_sha[sha];name='host-params/'+file
 else:
  name=f'graph-input-{i}.npy';np.save(root/name,a);dtype=str(a.dtype)
 inputs.append(dict(path=name,dtype=dtype,sha256=sha))
(root/'pi0-full-inputs.json').write_text(json.dumps(inputs,indent=2));print(len(inputs),'graph inputs, original source',len((root/'pi0-full.mlirbc').read_bytes()))
