"""Offline precision attribution on recorded solver inputs, not a device proof."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 import jax,mujoco
 jax.config.update('jax_enable_x64',False)
 from mujoco import mjx
 from .mujoco_newton_split import programs
 root=DATA/'decplm/mujoco-adaptive/newton-fp64-v1';path=root/'precision-attribution-v1.json'
 if path.exists():raise FileExistsError(path)
 proof=read_json(root/'reference.json');assert proof['passed'] and closed(proof['sources_sha256'])
 sources={**proof['sources_sha256'],str(root/'reference.json'):digest(root/'reference.json'),str(Path(__file__)):digest(__file__)}
 model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
 linear,_=programs(model);linear=jax.jit(linear,backend='cpu');records=[]
 for row in proof['records']:
  with np.load(root/row['file']) as z:values={k:z[k].copy() for k in z.files}
  for lane in range(16):
   a,m,s,f,j,d,t=[values[f'input_{i}'][lane] for i in range(7)]
   hm,gm=map(lambda x:np.asarray(x).astype('float64'),linear(a,m,s,a,f,j,d,t))
   h=values['matrix'][lane];g=values['gradient'][lane]
   solve=lambda matrix,gradient:np.linalg.solve((matrix+matrix.T)*.5,-gradient)
   reference=solve(h,g)
   errors={name:float(np.max(np.abs(solve(matrix,gradient)-reference))) for name,matrix,gradient in [('fp32_matrix',hm,g),('fp32_gradient',h,gm),('both_fp32',hm,gm)]}
   records.append(dict(step=row['step'],state=row['state'],lane=lane,matrix_error=float(abs(hm-h).max()),gradient_error=float(abs(gm-g).max()),direction_errors=errors))
 write_json(path,dict(passed=True,records=records,sources_sha256=sources,checked_at=now(),scope='Offline JAX32 arithmetic vs JAX64 recorded assembly, solved in CPU FP64. Diagnostic attribution only; not actual NPU outputs, trajectory accuracy or performance.',maximum_direction_errors={k:max(r['direction_errors'][k] for r in records) for k in errors}))
 print('PRECISION_ATTRIBUTION', {k:max(r['direction_errors'][k] for r in records) for k in errors},flush=True)
if __name__=='__main__':main()
