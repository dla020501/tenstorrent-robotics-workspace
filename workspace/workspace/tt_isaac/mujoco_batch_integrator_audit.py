"""Independent MuJoCo C integration and FK replay of batch persistent state."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_integrator_native import directory,sources
from .mujoco_precision_integrator import directory as original
from .mujoco_precision_kinematics import OUTPUTS


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');base=original()
    if path.exists():raise FileExistsError('Preserve independent batch integration audit')
    expected_schedule=[(b,kind,index) for b in (4,16) for kind,index in [*[('fixture',s) for s in range(0,88,b)],*[('persistent',s) for s in range(64)]]]
    if not n.get('passed') or not n.get('reset_isolation_verified') or not n.get('direct_state_handoff') or not closed(n.get('sources_sha256')) or any(n['sources_sha256'].get(k)!=v for k,v in sources().items()) or [(r['batch_size'],r['kind'],r['index']) for r in n['records']]!=expected_schedule:raise ValueError('Complete current native integration proof required')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));c=read_json(base/'contract.json');old=read_json(base/'native.json')
    report=dict(state='running',passed=False,sources_sha256={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__),str(DATA/'decplm/scene-mjx.mjb'):digest(DATA/'decplm/scene-mjx.mjb')},records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    states={};reset_hold_checks=0
    try:
        for row in n['records']:
            b,kind,index=row['batch_size'],row['kind'],row['index'];file=folder/row['file']
            if not row['passed'] or digest(file)!=row['output_sha256']:raise ValueError('Physical output changed')
            report['sources_sha256'][str(file)]=digest(file)
            with np.load(file) as a:actual={k:a[k].copy() for k in a.files}
            ids=[(index+e)%88 for e in range(b)]
            mask=([1]*b if kind=='fixture' or index==0 else [int(e%2==index%2) for e in range(b)] if index in (17,33) else [0]*b)
            if row['cases']!=ids or row['reset_mask']!=mask:raise ValueError('Schedule changed')
            np.testing.assert_array_equal(actual['reset_mask'],mask)
            if b not in states:states[b]=np.zeros((b,112),dtype='float64')
            expected=states[b];raw_error=0.;fk_error=0.
            for e,i in enumerate(ids):
                with np.load(base/c['cases'][i]['file']) as a:initial=a['initial'].copy()
                with np.load(base/old['cases'][i]['file']) as a:acc=a['acceleration'].copy()
                np.testing.assert_array_equal(actual['initial'][e],initial);np.testing.assert_array_equal(actual['acceleration'][e],acc)
                if mask[e]:expected[e]=initial
                elif kind=='persistent' and index in (17,33):reset_hold_checks+=1
                expected[e,57:111]+=acc.astype('float64')*model.opt.timestep
                mujoco.mj_integratePos(model,expected[e,:57],expected[e,57:111],model.opt.timestep)
                expected[e,111]+=model.opt.timestep
                np.testing.assert_allclose(actual['raw'][e],expected[e],rtol=1e-12,atol=1e-12)
                raw_error=max(raw_error,float(abs(actual['raw'][e]-expected[e]).max()))
                d=mujoco.MjData(model);d.qpos[:]=expected[e,:57];mujoco.mj_kinematics(model,d)
                wanted=np.concatenate([getattr(d,name).ravel() for name,_ in OUTPUTS]);raw=actual['fk_raw'][e]
                np.testing.assert_allclose(raw[:len(wanted)],wanted,rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(raw[len(wanted):],0.)
                fk_error=max(fk_error,float(abs(raw[:len(wanted)]-wanted).max()))
                for name,shape in OUTPUTS:np.testing.assert_allclose(actual['fk_'+name][e],getattr(d,name).reshape(shape).astype('float32'),rtol=1e-6,atol=2e-7)
            for name,wanted in (('time',expected[:,111]),('position',expected[:,:57]),('velocity',expected[:,57:111])):np.testing.assert_array_equal(actual[name],wanted.astype('float32'))
            report['records'].append(dict(**row,independent_c_verified=True,maximum_state_error=raw_error,maximum_fk_error=fk_error))
        report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in n['records']),batch_sizes=[4,16],fixture_environments=184,persistent_environments=1280,persistent_steps_per_batch=64,unreset_environment_checks=reset_hold_checks,direct_state_handoff_verified=True,independent_original_c_verified=True,scope='Fixture implicit accelerations; persistent integration and kinematics, not complete dynamics or full-scene trajectories')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_INTEGRATOR_AUDIT_PASS',report['environments'],reset_hold_checks,flush=True)
    return report

if __name__=='__main__':audit()
