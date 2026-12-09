"""Independent FP64 iteration evidence, sticky stopping and local-error audit."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import effective

def main():
 root=DATA/'decplm/mujoco-adaptive';folder=root/'newton-fp64-iteration-v1';search_folder=root/'newton-fp64-search-v1';path=folder/'audit.json'
 if path.exists():raise FileExistsError('Preserve iteration audit')
 sources={str(Path(__file__)):digest(__file__),str(ROOT/'tt_isaac/mujoco_precision_implicit.py'):digest(ROOT/'tt_isaac/mujoco_precision_implicit.py')}
 reports={}
 for p in (folder/'reference.json',folder/'native.json',search_folder/'native-v3.json'):
  value=read_json(p);assert value['passed'] and closed(value['sources_sha256']);sources.update(value['sources_sha256']);sources[str(p)]=digest(p);reports[str(p)]=value
 n=reports[str(folder/'native.json')];assert n['environments']==80 and n['original_iteration_bound']==50 and n['trace_allocation_tracking'] and not n['physics_cpu_fallback']
 sn=reports[str(search_folder/'native-v3.json')];assert sn['environments']==160 and sn['replays']==20 and sn['sticky_lanes']>0 and sn['trace_allocation_tracking'] and not sn['physics_cpu_fallback']
 for name in ('native.json','native-v2-termination.json'):
  p=search_folder/name;value=read_json(p);assert not value['passed'];sources[str(p)]=digest(p)
 with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
 maxima={k:0. for k in ('acceleration','force','reaction','cost','norm')};records=[]
 for row in n['records']:
  assert row['inputs_except_acceleration_unchanged']
  with np.load(folder/row['file']) as z:ref={k:z[k].copy() for k in z.files}
  p=folder/f"native-{row['step']}.npz";assert digest(p)==sources[str(p)]
  with np.load(p) as z:v={k:z[k].copy() for k in z.files}
  raw=v['raw'];np.testing.assert_array_equal(v['iterations'],ref['iterations']);assert np.all((v['iterations']>=1)&(v['iterations']<=50));assert np.all(v['flags'][:,0]==1) and not v['flags'][:,1:].any()
  np.testing.assert_array_equal(v['acceleration_carried'],raw[:,:54].astype('float32'))
  values=dict(acceleration=raw[:,:54],force=raw[:,64:292],reaction=raw[:,320:374],cost=raw[:,384],norm=raw[:,385])
  for key,value in values.items():np.testing.assert_allclose(value,ref[key],rtol=1e-8,atol=1e-7);maxima[key]=max(maxima[key],float(abs(value-ref[key]).max()))
  p=root/'batch16-control-stage-v1'/f"case-{row['step']}.npz";sources[str(p)]=digest(p)
  with np.load(p) as z:c={k:z[k].copy() for k in z.files}
  p=root/'batch16-control-stage-v2'/f"native-{row['step']}.npz"
  # Resolve the filename from the recorded manifest rather than assuming naming.
  manifest=read_json(root/'batch16-control-stage-v2/native.json');stage=next(r for r in manifest['records'] if r['step']==row['step']);p=root/'batch16-control-stage-v2'/stage['file'];assert digest(p)==stage['sha256'];sources[str(p)]=digest(p)
  with np.load(p) as z:previous={k:z[k].copy() for k in z.files}
  for lane in range(16):
   args={k:previous['field_'+k][lane].astype('float64') for k in ('qM','actuator_moment','qfrc_smooth')};m,rhs=effective(dict(**args,qfrc_constraint=values['reaction'][lane].astype('float32').astype('float64')),metadata)
   error=float(abs((np.linalg.solve(m,rhs)-c['c_implicit_acceleration'][lane])*.005).max());old=float(abs((previous['implicit_raw'][lane,:54]-c['c_implicit_acceleration'][lane])*.005).max())
   records.append(dict(step=row['step'],lane=lane,old_local_velocity_error=old,new_local_velocity_error=error,iterations=int(v['iterations'][lane])))
 for row in sn['records']:
  p=search_folder/f"native-v3-{row['step']}-{row['state']}.npz";assert digest(p)==sources[str(p)]
  with np.load(p) as z:
   done=z['flags'][:,0].astype(bool);assert z['raw'][done].tobytes()==z['sticky'][done].tobytes();np.testing.assert_array_equal(z['flags'][done],z['sticky_flags'][done])
 write_json(path,dict(passed=True,checked_at=now(),sources_sha256=sources,environments=80,search_environments=160,search_replays=20,iteration_replays=n['replays'],sticky_lanes=sn['sticky_lanes'],max_errors=maxima,records=records,iterations_exact=True,physics_cpu_fallback=False,trajectory_accuracy_verified=False,cpu_speedup_verified=False,scope='Full compact Newton convergence on device matches same-input CPU FP64; local implicit errors are diagnostic substitutions only. Full routing/world trajectory not installed.',prior_failures=['search native v1 compiler indentation warning','search native v2 stack overflow; explicit L1 scratch in v3']))
 print('FP64_ITERATION_AUDIT_PASS',maxima,'REPLAYS',n['replays'],'STICKY',sn['sticky_lanes'],flush=True)
 print('SELECTED_LOCAL_ERRORS',[r for r in records if (r['step'],r['lane']) in ((35,2),(39,2),(44,6),(61,2),(62,2))],flush=True)

if __name__=='__main__':main()
