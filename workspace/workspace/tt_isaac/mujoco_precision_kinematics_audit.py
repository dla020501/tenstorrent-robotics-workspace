"""Unmodified C replay of actual device FP64 body/geometry/site transforms."""
import numpy as np
from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_kinematics import directory, checked, OUTPUTS


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':
        raise ValueError('Pinned independent original C required')
    c=checked();folder=directory();n=read_json(folder/'native.json',{});path=folder/'audit.json'
    if path.exists():
        raise FileExistsError('Preserve independent C kinematic audit')
    if (not n.get('passed') or not n.get('native_verified') or n.get('state')!='checked'
        or not closed(n.get('sources_sha256')) or n.get('contract_sha256')!=digest(folder/'contract.json')
        or n.get('device_contract_sha256')!=digest(folder/'device-contract.json')
        or [r.get('case') for r in n.get('cases',[])]!=list(range(145))):
        raise ValueError('All actual physical kinematic records required')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    report=dict(state='running',passed=False,cases=[],native_sha256=digest(folder/'native.json'),
        contract_sha256=digest(folder/'contract.json'),auditor_sha256=digest(__file__),
        connected_physics_verified=False,task_success=False)
    try:
        for spec,row in zip(c['cases'],n['cases'],strict=True):
            if not row.get('passed') or not closed({str(folder/row['file']):row.get('output_sha256')}):
                raise ValueError('Physical kinematic raw output changed')
            with np.load(folder/row['file']) as a:
                actual={key:a[key].copy() for key in a.files}
            with np.load(folder/spec['file']) as a:
                qpos=a['qpos'].copy()
            np.testing.assert_array_equal(actual['input_qpos'],qpos)
            data=mujoco.MjData(model);data.qpos[:]=qpos;mujoco.mj_kinematics(model,data)
            expected=np.concatenate([getattr(data,name).ravel() for name,_ in OUTPUTS])
            np.testing.assert_allclose(actual['raw'][:len(expected)],expected,rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(actual['raw'][len(expected):],0.)
            errors={}
            for name,shape in OUTPUTS:
                wanted=getattr(data,name).reshape(shape).astype('float32')
                errors[name]=float(abs(actual[name]-wanted).max())
                np.testing.assert_allclose(actual[name],wanted,rtol=1e-6,atol=2e-7)
            report['cases'].append(dict(case=spec['case'],passed=True,file=row['file'],output_sha256=row['output_sha256'],
                raw_error=float(abs(actual['raw'][:len(expected)]-expected).max()),errors=errors))
        report.update(state='checked',passed=True,independent_original_c_verified=True,
            maximum_raw_error=max(row['raw_error'] for row in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,{**report,'checked_at':now()})
    print('PRECISION_KINEMATICS_C_AUDIT',len(report['cases']),report['maximum_raw_error'],flush=True)
    return report


if __name__=='__main__':
    audit()
