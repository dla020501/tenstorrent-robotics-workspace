"""Independent unmodified MuJoCo C and NumPy solve of actual device inputs."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import directory,checked,FIELDS


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent original C required')
    c=checked();folder=directory();n=read_json(folder/'native.json',{});path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve original-C implicit audit')
    if (not n.get('passed') or n.get('state')!='checked' or not n.get('native_verified')
        or not closed(n.get('sources_sha256')) or n.get('contract_sha256')!=digest(folder/'contract.json')
        or n.get('device_contract_sha256')!=digest(folder/'device-contract.json')
        or [r.get('case') for r in n.get('cases',[])]!=list(range(92))):
        raise ValueError('Complete actual native implicit records required')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    report=dict(state='running',passed=False,cases=[],native_sha256=digest(folder/'native.json'),
        contract_sha256=digest(folder/'contract.json'),auditor_sha256=digest(__file__),
        connected_physics_verified=False,speedup_verified=False,task_success=False)
    try:
        for spec,row in zip(c['cases'],n['cases'],strict=True):
            if not row.get('passed') or not closed({str(folder/row['file']):row.get('output_sha256')}):raise ValueError('Device raw output changed')
            with np.load(folder/row['file']) as a:actual={k:a[k].copy() for k in a.files}
            with np.load(folder/spec['file']) as a:
                for key in FIELDS:np.testing.assert_array_equal(actual[key],a[key])
            moment=actual['actuator_moment'].astype('float64')
            bias=model.actuator_biasprm[:,2]*(model.actuator_biastype==1)
            matrix=actual['qM'].astype('float64')+.005*(np.diag(model.dof_damping)-moment.T@(bias[:,None]*moment))
            rhs=actual['qfrc_smooth'].astype('float64')+actual['qfrc_constraint'].astype('float64')
            expected=np.linalg.solve(matrix,rhs)
            factor=matrix.copy();rank=mujoco.mju_cholFactor(factor,1e-15);oracle=np.empty(54)
            mujoco.mju_cholSolve(oracle,factor,rhs)
            if rank!=54:raise ValueError('Full-rank original C solve required')
            np.testing.assert_allclose(oracle,expected,rtol=1e-10,atol=1e-9)
            np.testing.assert_allclose(actual['raw'][:54],oracle,rtol=1e-10,atol=1e-9)
            np.testing.assert_array_equal(actual['raw'][54:],np.r_[54.,np.zeros(9)])
            np.testing.assert_array_equal(actual['acceleration'],actual['raw'][:54].astype('float32'))
            residual=float(abs(matrix@actual['raw'][:54]-rhs).max())
            if residual>1e-9:raise AssertionError('Independent C implicit equation residual failed')
            report['cases'].append(dict(case=spec['case'],passed=True,file=row['file'],output_sha256=row['output_sha256'],
                original_c_error=float(abs(actual['raw'][:54]-oracle).max()),numpy_error=float(abs(actual['raw'][:54]-expected).max()),residual=residual))
        report.update(state='checked',passed=True,independent_original_c_verified=True,
            maximum_raw_error=max(r['original_c_error'] for r in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('PRECISION_IMPLICIT_C_AUDIT',len(report['cases']),report['maximum_raw_error'],flush=True);return report


if __name__=='__main__':audit()
