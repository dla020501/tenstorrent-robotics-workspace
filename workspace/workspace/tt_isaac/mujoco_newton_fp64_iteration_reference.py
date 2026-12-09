"""CPU FP64 Newton loop with FP32 acceleration carry, original stopping limits."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 import jax,mujoco
 jax.config.update('jax_enable_x64',True)
 from mujoco import mjx
 from .mujoco_newton_split import programs
 root=DATA/'decplm/mujoco-adaptive';src=root/'newton-fp64-search-v1';folder=root/'newton-fp64-iteration-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError('Preserve iterative reference')
 ref=read_json(src/'reference.json');assert ref['passed'] and closed(ref['sources_sha256'])
 sources={**ref['sources_sha256'],str(src/'reference.json'):digest(src/'reference.json'),str(Path(__file__)):digest(__file__)}
 model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')));linear,search=programs(model);linear=jax.jit(linear,backend='cpu');search=jax.jit(search,backend='cpu');records=[]
 for row in ref['records']:
  if row['state']!='initial':continue
  with np.load(src/row['file']) as z:v={k:z[k].copy() for k in z.files}
  results=[];counts=[]
  for lane in range(16):
   a,m,s,f,j,d,r=[v[f'input_{i}'][lane].astype('float64') for i in range(7)];inputs=[a,m,s,v['free'][lane].astype('float64'),f,j,d,r]
   for iteration in range(50):
    h,g=map(np.asarray,linear(*inputs));factor=np.linalg.cholesky((h+h.T)*.5);direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,g));result=list(map(np.asarray,search(direction,*inputs)));inputs[0]=result[0].astype('float32').astype('float64')
    if result[3]:break
   else:raise RuntimeError('Original 50 iteration bound exceeded')
   results.append(result);counts.append(iteration+1)
  fields={f'input_{i}':v[f'input_{i}'] for i in range(7)};fields.update(free=v['free'],metadata=v['metadata'],iterations=np.array(counts,np.int32));fields.update({name:np.stack([r[i] for r in results]) for i,name in enumerate(('acceleration','force','reaction','done','cost','norm'))})
  p=folder/f"case-{row['step']}.npz";np.savez_compressed(p,**fields);sources[str(p)]=digest(p);records.append(dict(step=row['step'],file=p.name,sha256=digest(p),iterations=counts));print('FP64_ITERATION_REFERENCE',row['step'],counts,flush=True)
 write_json(path,dict(passed=True,checked_at=now(),sources_sha256=sources,records=records,environments=80,metadata=ref['metadata'],scope='CPU oracle only; same assembled input; no trajectory accuracy claim'))

if __name__=='__main__':main()
