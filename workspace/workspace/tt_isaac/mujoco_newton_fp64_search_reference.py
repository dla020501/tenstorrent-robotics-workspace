"""Same-input FP64 search oracle using actual recorded device directions."""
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
 root=DATA/'decplm/mujoco-adaptive';source=root/'newton-fp64-v1';folder=root/'newton-fp64-search-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError('Preserve search reference')
 audit=read_json(source/'audit.json');assert audit['passed'] and closed(audit['sources_sha256'])
 sources={**audit['sources_sha256'],str(source/'audit.json'):digest(source/'audit.json'),str(Path(__file__)):digest(__file__)}
 model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')));_,search=programs(model);search=jax.jit(search,backend='cpu');records=[]
 metadata=np.zeros(8,np.float64);metadata[:4]=[float(model.opt.impratio),float(model.stat.meaninertia)*54,float(model.opt.tolerance),int(model.opt.ls_iterations)]
 for row in read_json(source/'reference.json')['records']:
  with np.load(source/row['file']) as z:v={k:z[k].copy() for k in z.files}
  with np.load(source/f"case-{row['step']}-initial.npz") as z:free=z['input_0'].copy()
  with np.load(source/f"direction-{row['step']}-{row['state']}.npz") as z:direction=z['actual'].copy()
  results=[]
  for lane in range(16):
   a,m,s,f,j,d,r=[v[f'input_{i}'][lane].astype('float64') for i in range(7)]
   results.append(list(map(np.asarray,search(direction[lane,:54],a,m,s,free[lane].astype('float64'),f,j,d,r))))
  fields={f'input_{i}':v[f'input_{i}'] for i in range(7)};fields.update(free=free,direction=direction,metadata=metadata)
  fields.update({name:np.stack([r[i] for r in results]) for i,name in enumerate(('acceleration','force','reaction','done','cost','norm'))})
  p=folder/row['file'];np.savez_compressed(p,**fields);sources[str(p)]=digest(p);records.append(dict(step=row['step'],state=row['state'],file=p.name,sha256=digest(p)))
 write_json(path,dict(passed=True,checked_at=now(),sources_sha256=sources,records=records,environments=160,metadata=metadata.tolist(),scope='CPU diagnostic reference only; device direction readback is not fed to production physics'))
 print('FP64_SEARCH_REFERENCE_PASS',metadata,flush=True)

if __name__=='__main__':main()
