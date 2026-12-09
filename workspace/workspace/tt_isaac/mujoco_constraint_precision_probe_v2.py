"""CPU-only causal probes of constraint arithmetic and upstream input rounding."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import effective

def main():
 import jax,mujoco
 jax.config.update('jax_enable_x64',True)
 from mujoco import mjx
 from scipy.optimize import linear_sum_assignment
 from .mujoco_preconstraint_gather import build
 from .mujoco_newton_split import programs
 root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-stage-v4';path=folder/'constraint-probe-v2.json';n=read_json(folder/'native.json')
 if path.exists():raise FileExistsError('Preserve constraint probe')
 assert n['passed'] and closed(n['sources_sha256']);sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
 for name in ('mujoco_preconstraint_gather.py','mujoco_preconstraint.py','mujoco_newton_split.py','jax_newton.py','jax_contact_solver.py','mujoco_precision_implicit.py'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 constraint,*_=build();constraint=jax.jit(constraint,backend='cpu',compiler_options={'xla_disable_hlo_passes':'constant_folding'})
 model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')));linear,search=programs(model);linear=jax.jit(linear,backend='cpu');search=jax.jit(search,backend='cpu')
 with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],trajectory_accuracy_verified=False,physics_cpu_fallback=False)
 try:
  for row in n['records']:
   with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
   p=root/'batch16-control-stage-v3'/f"case-{row['step']}.npz";sources[str(p)]=digest(p)
   with np.load(p) as z:c={k:z[k].copy() for k in z.files}
   for lane in range(16):
    values=[v['field_'+k][lane].astype('float64') for k in ('qpos','qvel','subtree_com','cdof')]+[v['selected_'+str(i)][lane].copy() for i in range(9)]+[v['selected_count'][lane].copy()]
    values=[x.astype('float64') if np.issubdtype(x.dtype,np.floating) else x for x in values]
    count=int(values[-1]);assert count==int(c['c_ncon'][lane]);mapping=np.full(count,-1,np.int32)
    geom=values[12][:count];cgeom=c['c_contact_geom'][lane,:count]
    for pair in set(map(tuple,geom)):
     indices=np.where(np.all(geom==pair,axis=1))[0];other=np.where(np.all(cgeom==pair,axis=1))[0];assert len(indices)==len(other)
     cost=np.linalg.norm(values[5][indices,None,:]-c['c_contact_pos'][lane,other][None,:,:],axis=2)
     left,right=linear_sum_assignment(cost);mapping[indices[left]]=other[right]
    assert np.all(mapping>=0) and len(set(mapping.tolist()))==count
    private=[x.copy() for x in values];private[0]=c['c_qpos'][lane].copy()
    globals64=[x.copy() for x in values]
    for i,k in enumerate(('qpos','qvel','subtree_com','cdof')):globals64[i]=c['c_'+k][lane].copy()
    geometry=[x.copy() for x in values];combined=[x.copy() for x in globals64]
    for i,k in ((4,'dist'),(5,'pos'),(6,'frame')):
     for variant in (geometry,combined):variant[i][:count]=c['c_contact_'+k][lane,mapping].reshape(variant[i][:count].shape)
    native=[v[k][lane].astype('float64') for k in ('efc_J','efc_D','efc_aref')]
    variants={'native':native}
    for name,args in [('arithmetic64',values),('qpos64',private),('globals64',globals64),('geometry64',geometry),('combined64',combined)]:
     out=[np.asarray(x) for x in constraint(*args)];assert all(x.dtype==np.float64 for x in out);variants[name]=[x.astype('float32').astype('float64') for x in out]
     if name=='combined64':variants['combined64_raw']=out
    results={}
    for name,cons in variants.items():
     inputs=[v['field_qacc_smooth'][lane].astype('float64'),v['field_qM'][lane].astype('float64'),v['field_qfrc_smooth'][lane].astype('float64'),v['field_qacc_smooth'][lane].astype('float64'),v['friction'][lane].astype('float64'),*cons]
     for iteration in range(50):
      h,g=map(np.asarray,linear(*inputs));factor=np.linalg.cholesky((h+h.T)*.5);direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,g));out=list(map(np.asarray,search(direction,*inputs)));inputs[0]=out[0].astype('float32').astype('float64')
      if out[3]:break
     else:raise RuntimeError(f'Original 50-iteration bound exceeded {row["step"]}/{lane}/{name}')
     if name=='native':np.testing.assert_allclose(out[2].astype('float32'),v['solved_2'][lane],rtol=1e-6,atol=1e-6)
     args={k:v['field_'+k][lane].astype('float64') for k in ('qM','actuator_moment','qfrc_smooth')};m,rhs=effective(dict(**args,qfrc_constraint=out[2].astype('float32').astype('float64')),metadata)
     error=float(abs((np.linalg.solve(m,rhs)-c['c_implicit_acceleration'][lane])*.005).max())
     results[name]=dict(velocity_error=error,iterations=iteration+1,constraint_differences={key:float(abs(x-y).max()) for key,x,y in zip(('J','D','aref'),cons,native)})
    report['records'].append(dict(step=row['step'],lane=lane,contacts=count,variants=results))
   write_json(path,report);print('CONSTRAINT_PROBE_STEP',row['step'],[r for r in report['records'] if r['step']==row['step'] and r['lane'] in (2,6)],flush=True)
  report.update(passed=True,state='checked',environments=96,variants=7,scope='CPU substitutions only, identical matched contact pairs; never fed into production physics')
 except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
 finally:write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
