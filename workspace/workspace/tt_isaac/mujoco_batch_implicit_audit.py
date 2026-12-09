"""Independent original MuJoCo Cholesky and NumPy checks for batched implicit solves."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import FIELDS
from .mujoco_batch_implicit_native import directory


def audit():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    folder=directory();path=folder/'audit.json';base=folder.parent/'precision-implicit-v1';n=read_json(folder/'native.json')
    if path.exists():raise FileExistsError('Preserve batch implicit audit')
    assert n['passed'] and n['state']=='checked' and closed(n['sources_sha256'])
    assert [(r['batch_size'],r['start'],r['cases']) for r in n['records']]==[(b,s,[(s+e)%92 for e in range(b)]) for b in (4,16) for s in range(0,92,b)]
    kinds=('baseline','singular','mass-nan','moment-inf','smooth-nan','constraint-inf','recovery')
    assert [(r['batch_size'],r['kind']) for r in n['boundaries']]==[(b,k) for b in (4,16) for k in kinds]
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));bias=model.actuator_biasprm[:,2]*(model.actuator_biastype==1)
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)}
    report=dict(state='running',passed=False,records=[],boundaries=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);maxerr=maxres=0.;isolation=0;baseline={}
    try:
        for row in [*n['records'],*n['boundaries']]:
            p=folder/row['file'];assert row['passed'] and digest(p)==row['output_sha256'];sources[str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            b=row['batch_size'];kind=row.get('kind');expected_status=np.zeros(b,dtype='uint32')
            if kind not in (None,'baseline','recovery'):expected_status[1]=1;assert row['rejected']
            np.testing.assert_array_equal(v['status'][:,0],expected_status)
            for e in range(b):
                if kind:
                    values={k:v[k][e] for k in FIELDS}
                    with np.load(base/f'case-{e}.npz') as a:original={k:a[k].copy() for k in FIELDS}
                    if e!=1 or kind in ('baseline','recovery'):
                        for k in FIELDS:np.testing.assert_array_equal(values[k],original[k])
                else:
                    with np.load(base/f"case-{row['cases'][e]}.npz") as a:values={k:a[k].copy() for k in FIELDS}
                if expected_status[e]:
                    assert np.isnan(v['raw'][e,:54]).all();continue
                moment=values['actuator_moment'].astype('float64');matrix=values['qM'].astype('float64')+.005*(np.diag(model.dof_damping)-moment.T@(bias[:,None]*moment));rhs=values['qfrc_smooth'].astype('float64')+values['qfrc_constraint'].astype('float64')
                factor=matrix.copy();assert mujoco.mju_cholFactor(factor,1e-15)==54;oracle=np.empty(54);mujoco.mju_cholSolve(oracle,factor,rhs)
                np.testing.assert_allclose(oracle,np.linalg.solve(matrix,rhs),rtol=1e-10,atol=1e-9);np.testing.assert_allclose(v['raw'][e,:54],oracle,rtol=1e-10,atol=1e-9)
                np.testing.assert_array_equal(v['raw'][e,54:],np.r_[54.,np.zeros(9)]);np.testing.assert_array_equal(v['output'][e,:54],v['raw'][e,:54].astype('float32'))
                residual=float(abs(matrix@v['raw'][e,:54]-rhs).max());assert residual<1e-9;maxres=max(maxres,residual);maxerr=max(maxerr,float(abs(v['raw'][e,:54]-oracle).max()))
                if kind and kind!='baseline':
                    np.testing.assert_array_equal(v['raw'][e],baseline[b]['raw'][e]);np.testing.assert_array_equal(v['output'][e],baseline[b]['output'][e]);isolation+=1
            if kind=='baseline':baseline[b]=v
            report['boundaries' if kind else 'records'].append({**row,'independent_original_c_verified':True})
        report.update(state='checked',passed=True,sources_sha256=sources,environments=188,distinct_original_inputs=92,batch_sizes=[4,16],invalid_cases=10,unaffected_and_recovery_checks=isolation,maximum_raw_error=maxerr,maximum_residual=maxres,independent_original_c_verified=True,scope='Original effective mass and forces supplied as fixtures; full batch dynamics and trajectories unverified')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_IMPLICIT_AUDIT_PASS',maxerr,maxres,isolation,flush=True)

if __name__=='__main__':audit()
