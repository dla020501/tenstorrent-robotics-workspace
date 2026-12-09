"""CPU diagnostic: separate Newton assembly, search and state precision."""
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
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-stage-v2';path=folder/'mixed-probe-v2.json'
    if path.exists():raise FileExistsError('Preserve mixed probe')
    previous=read_json(folder/'precision-probe.json');assert previous['passed'] and closed(previous['sources_sha256'])
    sources={**previous['sources_sha256'],str(folder/'precision-probe.json'):digest(folder/'precision-probe.json'),str(Path(__file__)):digest(__file__)}
    functions={}
    for precision in (32,64):
        with jax.experimental.enable_x64(precision==64):
            model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
            linear,search=programs(model);functions[precision]=(jax.jit(linear,backend='cpu'),jax.jit(search,backend='cpu'))
    with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
    modes={'cpu32':(32,32,32),'linear64':(64,32,32),'search64':(32,64,32),'both64_state32':(64,64,32),'all64':(64,64,64)}
    report=dict(passed=False,state='running',sources_sha256=sources,records=[],trajectory_accuracy_verified=False,scope='CPU diagnostic only; never feeds production physics')
    try:
        for row in read_json(folder/'native.json')['records']:
            with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
            with np.load(root/'batch16-control-stage-v1'/f"case-{row['step']}.npz") as z:c={k:z[k].copy() for k in z.files}
            for lane in range(16):
                values=[v[k][lane].copy() for k in ('field_qacc_smooth','field_qM','field_qfrc_smooth','field_qacc_smooth','friction','efc_J','efc_D','efc_aref')]
                records={}
                for mode,(lp,sp,ap) in modes.items():
                    inputs=[x.copy() for x in values];converged=False
                    for iteration in range(50):
                        with jax.experimental.enable_x64(lp==64):
                            raw=[np.asarray(x) for x in functions[lp][0](*[x.astype(f'float{lp}') for x in inputs])]
                        assert all(x.dtype==np.dtype(f'float{lp}') for x in raw)
                        matrix,gradient=[x.astype('float64') for x in raw]
                        factor=np.linalg.cholesky((matrix+matrix.T)*.5)
                        direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,gradient))
                        with jax.experimental.enable_x64(sp==64):
                            result=[np.asarray(x) for x in functions[sp][1](direction.astype(f'float{sp}'),*[x.astype(f'float{sp}') for x in inputs])]
                        assert all(result[i].dtype==np.dtype(f'float{sp}') for i in (0,1,2,4,5))
                        inputs[0]=result[0].astype(f'float{ap}')
                        if result[3]:converged=True;break
                    args={k:v['field_'+k][lane].astype('float64') for k in ('qM','actuator_moment','qfrc_smooth')}
                    matrix,rhs=effective(dict(**args,qfrc_constraint=result[2].astype('float64')),metadata)
                    error=float(abs((np.linalg.solve(matrix,rhs)-c['c_implicit_acceleration'][lane])*.005).max())
                    records[mode]=dict(velocity_error=error,iterations=iteration+1,converged=converged,gradient_norm=float(result[5]))
                report['records'].append(dict(step=row['step'],lane=lane,modes=records))
            write_json(path,report);print('MIXED_PRECISION_STEP',row['step'],[r for r in report['records'] if r['step']==row['step'] and r['lane'] in (2,6)],flush=True)
        report.update(passed=True,state='checked',environments=80,variants=5,dtypes_verified=True,supersedes='mixed-probe.json: FP32 search was implicitly promoted by x64 default constants; do not use its precision labels')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
