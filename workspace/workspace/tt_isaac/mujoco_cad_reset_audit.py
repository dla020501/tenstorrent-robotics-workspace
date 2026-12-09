"""Unmodified C audit of actual reset observations and following native steps."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_cad_reset_probe import checked,directory


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    c=checked();folder=directory();n=read_json(folder/'native.json',{});path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent reset audit')
    if (not n.get('passed') or not n.get('native_reset_verified') or n.get('state')!='checked'
        or n.get('contract_sha256')!=digest(folder/'contract.json') or n.get('physics_cpu_fallback') is not False
        or not n.get('runtime',{}).get('private_reset_before_observation_sync')
        or [r.get('case') for r in n.get('cases',[])]!=list(range(4))):raise ValueError('All four actual resets required')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    report=dict(state='running',passed=False,cases=[],native_sha256=digest(folder/'native.json'),
        contract_sha256=digest(folder/'contract.json'),auditor_sha256=digest(__file__),connected_physics_verified=False,task_success=False)
    try:
        for spec,row in zip(c['cases'],n['cases'],strict=True):
            if not row.get('passed') or not closed({str(folder/row['reset_file']):row.get('reset_sha256'),
                str(folder/row['file']):row.get('output_sha256')}):raise ValueError('Actual reset/step output changed')
            with np.load(folder/spec['file']) as a:reference={k:a[k].copy() for k in a.files}
            with np.load(folder/row['reset_file']) as a:reset={k:a[k].copy() for k in a.files}
            with np.load(folder/row['file']) as a:step={k:a[k].copy() for k in a.files}
            data=mujoco.MjData(model)
            for k in ('qpos','qvel','ctrl'):getattr(data,k)[:]=reference[k]
            initial=np.r_[data.qpos.copy(),data.qvel.copy(),0.]
            np.testing.assert_array_equal(reset['private'],initial);mujoco.mj_forward(model,data)
            errors={}
            for k in reset:
                if k=='private':continue
                expected=getattr(data,k).reshape(reset[k].shape).astype('float32')
                np.testing.assert_allclose(reset[k],expected,rtol=1e-6,atol=2e-7)
                errors[k]=float(abs(reset[k]-expected).max())
            data=mujoco.MjData(model)
            for k in ('qpos','qvel','ctrl'):getattr(data,k)[:]=reference[k]
            mujoco.mj_step(model,data)
            step_errors={k:float(abs(step[k]-getattr(data,k)).max()) for k in ('qpos','qvel')}
            if step_errors['qpos']>=1e-4 or step_errors['qvel']>=1e-3:raise AssertionError('Original one-step bounds failed')
            expected=initial.copy();expected[57:111]+=step['implicit_acceleration'].astype('float64')*.005
            mujoco.mj_integratePos(model,expected[:57],expected[57:111],.005);expected[111]=.005
            np.testing.assert_allclose(step['private'],expected,rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(step['qpos'],step['private'][:57].astype('float32'))
            np.testing.assert_array_equal(step['qvel'],step['private'][57:111].astype('float32'))
            if step['efc_force'].shape!=(37521,) or not all(np.isfinite(v).all() for v in step.values()):raise ValueError('Complete finite force/state data required')
            report['cases'].append(dict(case=spec['case'],passed=True,reset_errors=errors,step_errors=step_errors,
                reset_file=row['reset_file'],reset_sha256=row['reset_sha256'],file=row['file'],output_sha256=row['output_sha256']))
        report.update(state='checked',passed=True,independent_original_c_verified=True,private_reset_order_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('CAD_PRIVATE_RESET_C_AUDIT',len(report['cases']),flush=True);return report


if __name__=='__main__':audit()
