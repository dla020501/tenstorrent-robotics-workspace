"""Resolve Newton for separate dynamics substitutions; CPU diagnostics only."""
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
 from .mujoco_newton_split import programs
 root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-stage-v4';path=folder/'dynamics-probe.json';n=read_json(folder/'native.json');prior=read_json(folder/'constraint-probe-v3.json')
 if path.exists():raise FileExistsError('Preserve dynamics precision probe')
 assert n['passed'] and prior['passed'] and closed(prior['sources_sha256']);sources={**prior['sources_sha256'],str(folder/'constraint-probe-v3.json'):digest(folder/'constraint-probe-v3.json'),str(Path(__file__)):digest(__file__)}
 model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')));linear,search=programs(model);linear=jax.jit(linear,backend='cpu');search=jax.jit(search,backend='cpu')
 with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],trajectory_accuracy_verified=False,physics_cpu_fallback=False)
 def rounded(x):return x.astype('float32').astype('float64')
 try:
  for row in n['records']:
   with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
   with np.load(root/'batch16-control-stage-v3'/f"case-{row['step']}.npz") as z:c={k:z[k].copy() for k in z.files}
   for lane in range(16):
    mass=v['field_qM'][lane].astype('float64');smooth=v['field_qfrc_smooth'][lane].astype('float64');cmass=c['c_qM'][lane];csmooth=c['c_qfrc_smooth'][lane]
    variants={'native':(mass,smooth),'mass_c32':(rounded(cmass),smooth),'mass_c64':(cmass,smooth),'smooth_c32':(mass,rounded(csmooth)),'smooth_c64':(mass,csmooth),'mass_smooth_c32':(rounded(cmass),rounded(csmooth)),'mass_smooth_c64':(cmass,csmooth)}
    for key,sign in (('qfrc_bias',-1),('qfrc_passive',1),('qfrc_actuator',1)):
     variants[key+'_c32']=(mass,rounded(smooth+sign*(c['c_'+key][lane]-v['field_'+key][lane])))
    results={}
    for name,(m,s) in variants.items():
     free=v['field_qacc_smooth'][lane].astype('float64') if name=='native' else rounded(np.linalg.solve(m,s))
     inputs=[free.copy(),m,s,free.copy(),v['friction'][lane].astype('float64'),*[v[k][lane].astype('float64') for k in ('efc_J','efc_D','efc_aref')]]
     for iteration in range(50):
      h,g=map(np.asarray,linear(*inputs));factor=np.linalg.cholesky((h+h.T)*.5);direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,g));out=list(map(np.asarray,search(direction,*inputs)));inputs[0]=rounded(out[0])
      if out[3]:break
     else:raise RuntimeError(f'Original 50 bound exceeded {row["step"]}/{lane}/{name}')
     if name=='native':np.testing.assert_allclose(rounded(out[2]),v['solved_2'][lane],rtol=1e-6,atol=1e-6)
     args=dict(qM=m,actuator_moment=v['field_actuator_moment'][lane].astype('float64'),qfrc_smooth=s,qfrc_constraint=rounded(out[2]));matrix,rhs=effective(args,metadata)
     error=float(abs((np.linalg.solve(matrix,rhs)-c['c_implicit_acceleration'][lane])*.005).max())
     results[name]=dict(velocity_error=error,iterations=iteration+1,gradient_norm=float(out[5]))
    report['records'].append(dict(step=row['step'],lane=lane,variants=results))
   write_json(path,report);print('DYNAMICS_PROBE_STEP',row['step'],[r for r in report['records'] if r['step']==row['step'] and r['lane'] in (2,6)],flush=True)
  report.update(passed=True,state='checked',environments=96,variants=10,scope='CPU diagnostics with Newton re-solved after each dynamics substitution; no CPU feedback to device physics')
 except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
 finally:write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
