"""Independent saved-output audit for FP64 device assembly and direction."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
 folder=DATA/'decplm/mujoco-adaptive/newton-fp64-v1';path=folder/'audit.json'
 if path.exists():raise FileExistsError('Preserve FP64 audit')
 sources={str(Path(__file__)):digest(__file__)};reports={}
 for name in ('reference.json','host-v2.json','native-v2.json','native-direction.json'):
  value=read_json(folder/name);assert value['passed'] and closed(value['sources_sha256']);sources.update(value['sources_sha256']);sources[str(folder/name)]=digest(folder/name);reports[name]=value
 failure=read_json(folder/'native.json');assert not failure['passed'];sources[str(folder/'native.json')]=digest(folder/'native.json')
 for name in ('native-v2.json','native-direction.json'):
  n=reports[name];assert n['environments']==160 and n['replays']==10 and n['trace_allocation_tracking'] and not n['physics_cpu_fallback'] and not n['trajectory_accuracy_verified'] and not n['cpu_speedup_verified']
  assert all(r['inputs_unchanged'] for r in n['records'])
 maximum={k:0. for k in ('matrix','gradient','force','reaction','direction','relative_linear_residual')};records=[]
 for row in reports['reference.json']['records']:
  with np.load(folder/row['file']) as z:expected={k:z[k].copy() for k in z.files}
  p=folder/f"native-direction-{row['step']}-{row['state']}.npz";assert digest(p)==sources[str(p)]
  with np.load(p) as z:actual={k:z[k].copy() for k in z.files}
  for name,value in actual.items():
   np.testing.assert_allclose(value,expected[name],rtol=1e-10,atol=1e-9);maximum[name]=max(maximum[name],float(abs(value-expected[name]).max()))
  p=folder/f"direction-{row['step']}-{row['state']}.npz";assert digest(p)==sources[str(p)]
  with np.load(p) as z:direction=z['actual'].copy()
  assert np.isfinite(direction).all() and np.all(direction[:,54]==54)
  for lane in range(16):
   m=actual['matrix'][lane];m=(m+m.T)*.5;g=actual['gradient'][lane];d=direction[lane,:54];reference=expected['matrix'][lane];reference=(reference+reference.T)*.5
   cpu=-np.linalg.solve(reference,expected['gradient'][lane]);np.testing.assert_allclose(d,cpu,rtol=1e-8,atol=1e-7)
   residual=float(np.linalg.norm(m@d+g)/max(1.,np.linalg.norm(g),np.linalg.norm(m@d)));assert residual<1e-10
   maximum['direction']=max(maximum['direction'],float(abs(d-cpu).max()));maximum['relative_linear_residual']=max(maximum['relative_linear_residual'],residual)
  records.append(dict(step=row['step'],state=row['state'],environments=16))
 write_json(path,dict(passed=True,checked_at=now(),sources_sha256=sources,records=records,environments=160,max_errors=maximum,assembly_replays=10,assembly_direction_replays=10,device_execution='Software FP64 on four device RISC cores per environment; not Tensix FP64 tensor hardware',physics_cpu_fallback=False,trajectory_accuracy_verified=False,cpu_speedup_verified=False,prior_failure='native.json: 32-byte friction row transfer layout; corrected with 64-byte rows in v2',remaining='FP64 search, sticky per-environment stopping, full/compact integration, full controlled trajectory and matched timing remain unverified'))
 print('FP64_AUDIT_PASS',maximum,flush=True)

if __name__=='__main__':main()
