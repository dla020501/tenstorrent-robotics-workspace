"""Replay original C event semantics and audit every controlled private-state step."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-triangular-feedback-v1';reference=root/'batch16-control-v1';path=folder/'audit.json';n=read_json(folder/'native.json');r=read_json(reference/'reference.json')
    if path.exists():raise FileExistsError('Preserve independent control audit')
    assert n['passed'] and n['trace_allocation_tracking'] and not n['physics_cpu_fallback'] and closed(n['sources_sha256']) and r['passed'] and closed(r['sources_sha256'])
    assert [v['step'] for v in n['records']]==list(range(64)) and n['batch_size']==16 and n['reset_events']==24
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    previous_proof=root/'batch16-dd-parallel-search-v2/audit.json';previous=read_json(previous_proof)
    assert previous['passed'] and closed(previous['sources_sha256'])
    sources.update(previous['sources_sha256']);sources[str(previous_proof)]=digest(previous_proof)
    with np.load(reference/'schedule.npz') as z:s={k:z[k].copy() for k in z.files}
    with np.load(reference/'cpu.npz') as z:cpu={k:z[k].copy() for k in z.files}
    assert s['controls'].shape==(64,16,36) and s['reset_masks'].sum()==24 and np.all(s['reset_masks'].sum(axis=0)>=1)
    assert np.any(s['controls'][16:]!=s['controls'][0])
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));states=[]
    for initial in s['initial']:
        d=mujoco.MjData(model);d.qpos[:]=initial[:57];d.qvel[:]=initial[57:111];d.time=initial[111];states.append(d)
    report=dict(passed=False,state='running',records=[],sources_sha256=sources,cpu_speedup_verified=False,complete_batched_physics_verified=False);previous=s['initial'].copy();maxpos=maxvel=0.;rounds=full_calls=0
    try:
        for row in n['records']:
            step=row['step'];p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
            with np.load(p) as z:a={k:z[k].copy() for k in z.files}
            mask=s['reset_masks'][step].astype(bool)
            assert a['before_reset'].tobytes()==previous.tobytes() and a['reset_mask'].tobytes()==s['reset_masks'][step].tobytes()
            assert a['after_reset'][~mask].tobytes()==previous[~mask].tobytes() and a['after_reset'][mask].tobytes()==s['reset_states'][step][mask].tobytes()
            assert a['controls'].tobytes()==s['controls'][step].tobytes() and np.isfinite(a['state']).all()
            assert np.all((a['iterations']>=1)&(a['iterations']<=50));full=a['full_mask'].astype(bool);full_calls+=int(full.sum())
            if not full.all():rounds+=int(a['iterations'][~full].max())
            errors=[]
            for lane,d in enumerate(states):
                np.testing.assert_array_equal(np.r_[d.qpos,d.qvel,d.time],cpu['before_reset'][step,lane])
                if mask[lane]:
                    mujoco.mj_resetData(model,d);initial=s['reset_states'][step,lane];d.qpos[:]=initial[:57];d.qvel[:]=initial[57:111];d.time=initial[111]
                np.testing.assert_array_equal(np.r_[d.qpos,d.qvel,d.time],cpu['after_reset'][step,lane])
                d.ctrl[:]=s['controls'][step,lane];d.qfrc_applied[:]=s['qfrc_applied'][lane];d.xfrc_applied[:]=s['xfrc_applied'][lane];mujoco.mj_step(model,d)
                np.testing.assert_array_equal(np.r_[d.qpos,d.qvel,d.time],cpu['state'][step,lane]);v=a['state'][lane];pos=float(abs(v[:57]-d.qpos).max());vel=float(abs(v[57:111]-d.qvel).max());maxpos=max(maxpos,pos);maxvel=max(maxvel,vel);assert abs(v[111]-d.time)<1e-15
                errors.append(dict(lane=lane,qpos=pos,qvel=vel,passed=pos<1e-4 and vel<1e-3))
            previous=a['state'];report['records'].append(dict(step=step,passed=all(e['passed'] for e in errors),errors=errors));write_json(path,report)
        assert all(r['passed'] for r in report['records']),'Original qpos 1e-4 / qvel 1e-3 bounds exceeded'
        assert n['trace_replays'][:8]==[64]*7+[rounds] and n['trace_replays'][8]==full_calls
        report.update(passed=True,state='checked',steps=64,environments=1024,distinct_initial_states=16,reset_events=24,reset_lanes=16,control_change_start=16,control_amplitude=.002,unreset_state_bit_exact=True,reset_targets_bit_exact=True,independent_original_c_verified=True,trace_allocation_tracking=True,trace_replays=n['trace_replays'],maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,scope='Sixteen distinct initial states; deterministic 0.002-amplitude controls, 24 selective resets and original C 64-step replay. Wider workloads, task success and CPU speedup remain unproven.')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'maximum_qpos_error':maxpos,'maximum_qvel_error':maxvel,'checked_at':now()})
    print('CONTROL_AUDIT_PASS',maxpos,maxvel)

if __name__=='__main__':main()
