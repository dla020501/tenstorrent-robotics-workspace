"""Independent original MuJoCo C full-step replay, unchanged trajectory bounds."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_world_native import directory


def audit():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');source=folder.parent/'batch-dynamics-v1'
    if path.exists():raise FileExistsError('Preserve full batch snapshot independent audit')
    assert n['passed'] and n['state']=='executed' and n['physics_cpu_fallback'] is False and closed(n['sources_sha256'])
    order=[pose*4+variant for variant in range(4) for pose in range(18)]
    assert [r['cases'] for r in n['records']]==[order[s:s+4] for s in range(0,72,4)]
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)}
    report=dict(state='running',passed=False,records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);maxpos=maxvel=0.
    try:
        for row in n['records']:
            p=folder/row['file'];assert row['finite'] and digest(p)==row['sha256'];sources[str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            errors=[]
            for e,i in enumerate(row['cases']):
                with np.load(source/f'case-{i}.npz') as a:inputs={k:a['input_'+k].copy() for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied')}
                d=mujoco.MjData(model)
                for k,x in inputs.items():getattr(d,k)[:]=x
                mujoco.mj_step(model,d)
                position=float(abs(v['state'][e,:57]-d.qpos).max());velocity=float(abs(v['state'][e,57:111]-d.qvel).max());maxpos=max(maxpos,position);maxvel=max(maxvel,velocity)
                errors.append(dict(case=i,qpos=position,qvel=velocity,passed=position<1e-4 and velocity<1e-3))
                assert v['state'][e,111]==d.time==.005
            report['records'].append(dict(**row,errors=errors,passed=all(x['passed'] for x in errors)));write_json(path,report)
            print('BATCH_WORLD_C_AUDIT',row['batch'],errors,flush=True)
        assert all(r['passed'] for r in report['records']),'Original qpos 1e-4 / qvel 1e-3 full-step bounds exceeded'
        report.update(state='checked',passed=True,sources_sha256=sources,environments=72,original_states=18,applied_force_variants=4,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,independent_original_c_verified=True,snapshot_physics_verified=True,scope='Actual state-derived full batch steps at 72 independent initial states; persistent continuous accuracy, trace capture and CPU throughput remain unverified')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}',maximum_qpos_error=maxpos,maximum_qvel_error=maxvel);raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_WORLD_C_AUDIT_PASS',maxpos,maxvel,flush=True)

if __name__=='__main__':audit()
