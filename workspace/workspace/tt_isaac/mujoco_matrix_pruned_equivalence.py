"""Prove full recorded execution is unchanged by removing unused tensor work."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 root=DATA/'decplm/mujoco-adaptive';candidate=root/'batch16-matrix-pruned-v2';baseline=root/'batch16-tensor-matrix-v1';out=candidate/'equivalence.json'
 if out.exists():raise FileExistsError(out)
 sources={str(Path(__file__)):digest(__file__)}
 for folder in (candidate,baseline):
  for name in ('native.json','audit.json'):
   p=folder/name;proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256'])
   sources.update(proof['sources_sha256']);sources[str(p)]=digest(p)
 records=[]
 for step in range(64):
  paths=[folder/f'step-{step}.npz' for folder in (candidate,baseline)]
  for p in paths:sources[str(p)]=digest(p)
  with np.load(paths[0]) as a,np.load(paths[1]) as b:
   assert set(a.files)==set(b.files)
   for key in a.files:
    assert a[key].shape==b[key].shape and a[key].dtype==b[key].dtype and a[key].tobytes()==b[key].tobytes(),(step,key)
  records.append(dict(step=step,all_saved_arrays_bit_exact=True))
 write_json(out,dict(passed=True,sources_sha256=sources,records=records,environments=1024,scope='All saved states, reset data, controls, iterations and routing arrays bit-exact to the independently audited tensor-Hessian/FP64-gradient baseline.',checked_at=now()))
 print('PRUNED_EQUIVALENCE_PASS',1024,flush=True)
if __name__=='__main__':main()
