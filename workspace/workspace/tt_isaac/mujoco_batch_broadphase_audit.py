"""Independent NumPy broadphase and original C FK audit of saved device outputs."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_broadphase_native import directory,sources
from .decplm_replay_probe import BroadphaseOracle
from .mujoco_precision_kinematics import directory as fk_directory


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');ref=read_json(DATA/'decplm/mujoco-broadphase/fused-v1/reference.json');fc=read_json(fk_directory()/'contract.json')
    if path.exists():raise FileExistsError('Preserve independent batch broadphase audit')
    schedule=[(b,kind,i) for b in (4,16) for kind,i in [*[('fixture',s) for s in range(0,430,b)],*[('invalid',s) for s in range(6)],('recovery',0),*[('kinematics',s) for s in range(0,145,b)]]]
    if not n.get('passed') or not closed(n.get('sources_sha256')) or any(n['sources_sha256'].get(k)!=v for k,v in sources().items()) or not n.get('trace_allocation_tracking') or not n.get('direct_kinematics_handoff') or n.get('trace_replays')!=149 or [(r['batch_size'],r['kind'],r['index']) for r in n['records']]!=schedule:raise ValueError('Complete current device batch proof required')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));oracle=BroadphaseOracle(DATA/'decplm')
    report=dict(state='running',passed=False,sources_sha256={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)},records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    try:
        for row in n['records']:
            b,kind,index=row['batch_size'],row['kind'],row['index'];p=folder/row['file']
            if not row['passed'] or digest(p)!=row['output_sha256']:raise ValueError('Physical output changed')
            report['sources_sha256'][str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            ids=[(index+e)%(145 if kind=='kinematics' else 430) for e in range(b)] if kind in ('fixture','kinematics') else list(range(b))
            invalid=index%b if kind=='invalid' else None
            if row['cases']!=ids or row['invalid_environment']!=invalid:raise ValueError('Expected routing changed')
            for e,i in enumerate(ids):
                if kind=='kinematics':
                    with np.load(fk_directory()/fc['cases'][i]['file']) as a:qp=a['qpos'].copy()
                    np.testing.assert_array_equal(v['input_qpos'][e],qp)
                    d=mujoco.MjData(model);d.qpos[:]=qp;mujoco.mj_kinematics(model,d)
                    pos,rot=d.geom_xpos.astype('float32'),d.geom_xmat.reshape(118,3,3).astype('float32')
                    np.testing.assert_allclose(v['position'][e],pos,rtol=1e-6,atol=2e-7)
                    np.testing.assert_allclose(v['rotation'][e],rot,rtol=1e-6,atol=2e-7)
                else:
                    p0=ref['cases'][i]['file']
                    if digest(p0)!=ref['cases'][i]['sha256']:raise ValueError('Original geometry changed')
                    report['sources_sha256'][p0]=digest(p0)
                    with np.load(p0) as a:pos,rot=[a[k].copy() for k in (('geom_xpos','geom_xmat') if 'geom_xpos' in a else ('position','rotation'))]
                    if e==invalid:(pos,rot)[index//3].flat[-1]=(np.nan,np.inf,-np.inf)[index%3]
                    np.testing.assert_array_equal(v['position'][e],pos);np.testing.assert_array_equal(v['rotation'][e],rot)
                wanted=(np.ones(2402,np.uint32),np.ones(185,np.uint32)) if e==invalid else oracle.evaluate(pos,rot)
                for key,w in zip(('pairs','groups'),wanted,strict=True):np.testing.assert_array_equal(v[key][e],w)
                np.testing.assert_array_equal(v['status'][e],np.r_[int(e==invalid),np.zeros(7)].astype('uint32'))
            report['records'].append(dict(**row,independent_verified=True))
        report.update(state='checked',passed=True,environments=1312,fixture_environments=864,kinematics_environments=308,boundary_recovery_environments=140,invalid_inputs=12,trace_replays=149,batch_sizes=[4,16],independent_broadphase_verified=True,original_c_kinematics_handoff_verified=True,invalid_environment_isolation_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_BROADPHASE_AUDIT_PASS',report['environments'],flush=True)
    return report

if __name__=='__main__':audit()
