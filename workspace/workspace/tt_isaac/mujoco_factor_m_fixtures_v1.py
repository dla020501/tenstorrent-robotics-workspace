"""Offline physical mass fixtures from audited states; no runtime physics feedback."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 import mujoco
 assert mujoco.__version__=='3.3.2'
 root=DATA/'decplm';folder=root/'mujoco-adaptive/factor-m-fixtures-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 p=root/'mujoco-adaptive/batch16-factor-dma-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 p=root/'scene-mjx.mjb';sources[str(p)]=digest(p);model=mujoco.MjModel.from_binary_path(str(p));data=mujoco.MjData(model);rng=np.random.default_rng(71321);records=[];fingerprints=[]
 for step in (0,7,15,31,47,63):
  p=root/'mujoco-adaptive/batch16-factor-dma-v1'/f'step-{step}.npz';sources[str(p)]=digest(p)
  with np.load(p) as z:states=z['state'].copy()
  for perturb in (False,True):
   matrices=[];positions=[]
   for state in states:
    mujoco.mj_resetData(model,data);data.qpos[:]=state[:57];data.qvel[:]=state[57:111]
    if perturb:mujoco.mj_integratePos(model,data.qpos,rng.normal(size=model.nv),.15)
    mujoco.mj_forward(model,data);matrix=np.zeros((54,54),np.float64);mujoco.mj_fullM(model,matrix,data.qM);matrices.append(matrix.astype(np.float32));positions.append(data.qpos.copy())
   mass=np.stack(matrices);assert np.isfinite(mass).all() and np.array_equal(mass,mass.transpose(0,2,1))
   factor=np.linalg.cholesky(mass.astype(np.float64)).transpose(0,2,1)
   name=f'step-{step}-perturb-{int(perturb)}.npz';p=folder/name;np.savez_compressed(p,mass=mass,qpos=np.stack(positions),upper_reference=factor);sources[str(p)]=digest(p)
   records.append(dict(file=name,sha256=digest(p),step=step,perturbed=perturb,environments=16,minimum_diagonal=float(np.diagonal(factor,axis1=1,axis2=2).min())))
   fingerprints.extend(x.tobytes() for x in mass)
 write_json(path,dict(passed=True,sources_sha256=sources,records=records,environments=len(fingerprints),distinct_matrices=len(set(fingerprints)),scope='Offline CPU-generated physical qM fixtures only; upper_reference is high precision diagnostic, not original NPU arithmetic oracle. Native baseline graph and replacement comparisons still required.',checked_at=now()))
 print('MASS_FIXTURES',len(fingerprints),len(set(fingerprints)))
if __name__=='__main__':main()
