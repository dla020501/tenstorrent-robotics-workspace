"""Audit stopped continuous prefix without promoting it to a completed trajectory."""
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .decplm_replay_probe import BroadphaseOracle


def audit():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm';folder=root/'mujoco-adaptive/batch-world-v1';path=folder/'prefix-audit.json';n=read_json(folder/'continuous.json')
    if path.exists():raise FileExistsError('Preserve stopped-prefix diagnostic')
    assert n['state']=='failed' and 'g92' in n['error'] and closed(n['sources_sha256']) and len(n['records'])==34
    model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));states=[];sources={**n['sources_sha256'],str(folder/'continuous.json'):digest(folder/'continuous.json'),str(__file__):digest(__file__)}
    for i in n['initial_cases']:
        d=mujoco.MjData(model)
        with np.load(root/'mujoco-adaptive/batch-dynamics-v1'/f'case-{i}.npz') as a:
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=a['input_'+k]
        states.append(d)
    rows=[];maxpos=maxvel=0.
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as a:state=a['state'].copy()
        errors=[]
        for e,d in enumerate(states):
            mujoco.mj_step(model,d);pos=float(abs(state[e,:57]-d.qpos).max());vel=float(abs(state[e,57:111]-d.qvel).max());maxpos=max(maxpos,pos);maxvel=max(maxvel,vel);errors.append(dict(environment=e,qpos=pos,qvel=vel,passed=pos<1e-4 and vel<1e-3))
        rows.append(dict(step=row['step'],errors=errors,passed=all(r['passed'] for r in errors)))
    schema=read_json(root/'runtime/schema.json');index=next(i for i,g in enumerate(schema['groups']) if g['id']=='g92');oracle=BroadphaseOracle(root);cpu_flags=[];npu_flags=[]
    for e,d in enumerate(states):
        mujoco.mj_kinematics(model,d);_,flags=oracle.evaluate(d.geom_xpos.astype('float32'),d.geom_xmat.reshape(118,3,3).astype('float32'));cpu_flags.append(bool(flags[index]))
        candidate=mujoco.MjData(model);candidate.qpos[:]=state[e,:57];mujoco.mj_kinematics(model,candidate);_,flags=oracle.evaluate(candidate.geom_xpos.astype('float32'),candidate.geom_xmat.reshape(118,3,3).astype('float32'));npu_flags.append(bool(flags[index]))
    report=dict(passed=all(r['passed'] for r in rows),state='diagnostic',completed_steps=34,environments=136,records=rows,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,cpu_g92_active=cpu_flags,npu_state_g92_active=npu_flags,sources_sha256=sources,continuous_physics_verified=False,cpu_speedup_verified=False,scope='Stopped 34-step prefix only; missing g92 must be implemented, original 64-step acceptance remains incomplete',checked_at=now());write_json(path,report);print('BATCH_WORLD_PREFIX_AUDIT',report['passed'],maxpos,maxvel,cpu_flags,npu_flags,flush=True)

if __name__=='__main__':audit()
