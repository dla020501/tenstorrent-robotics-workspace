"""Original C event-driven trajectories with varying controls and selective resets."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .decplm_replay_probe import BroadphaseOracle
CASES=list(range(0,64,4))


def main():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm';base=root/'mujoco-adaptive';folder=base/'batch16-control-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve control/reset reference')
    proof=read_json(base/'batch16-extra-contacts-v1/audit.json');assert proof['passed'] and closed(proof['sources_sha256'])
    sources={**proof['sources_sha256'],str(base/'batch16-extra-contacts-v1/audit.json'):digest(base/'batch16-extra-contacts-v1/audit.json'),str(Path(__file__)):digest(__file__)}
    model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));fixtures=[];states=[]
    for case in CASES:
        p=base/'batch-dynamics-v1'/f'case-{case}.npz';sources[str(p)]=digest(p)
        with np.load(p) as z:v={k:z['input_'+k].copy() for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied')}
        d=mujoco.MjData(model)
        for k,x in v.items():getattr(d,k)[:]=x
        states.append(d);fixtures.append(v)
    initial=np.stack([np.r_[v['qpos'].astype('float64'),v['qvel'].astype('float64'),0.] for v in fixtures]);assert len({v.tobytes() for v in initial})==16
    base_ctrl=np.stack([v['ctrl'] for v in fixtures]);force=np.stack([v['qfrc_applied'] for v in fixtures]);external=np.stack([v['xfrc_applied'] for v in fixtures])
    limited=model.actuator_ctrllimited.astype(bool);lo=model.actuator_ctrlrange[:,0];hi=model.actuator_ctrlrange[:,1]
    low=lo.astype('float32');high=hi.astype('float32');low=np.where(low<lo,np.nextafter(low,np.float32(np.inf)),low);high=np.where(high>hi,np.nextafter(high,np.float32(-np.inf)),high)
    ctrl=[];masks=[];resets=[];cpu=[];before=[];after=[];coverage=[];geometry={}
    oracle=BroadphaseOracle(root);schema=read_json(root/'runtime/schema.json')
    for step in range(64):
        mask=np.zeros(16,np.uint32)
        if 24<=step<40:mask[step-24]=1
        if step==48:mask[1::2]=1
        targets=initial[[(lane+5)%16 for lane in range(16)]].copy()
        before.append(np.stack([np.r_[d.qpos,d.qvel,d.time] for d in states]))
        for lane in np.flatnonzero(mask):
            mujoco.mj_resetData(model,states[lane]);states[lane].qpos[:]=targets[lane,:57];states[lane].qvel[:]=targets[lane,57:111];states[lane].time=targets[lane,111]
        after.append(np.stack([np.r_[d.qpos,d.qvel,d.time] for d in states]))
        assert np.array_equal(after[-1][mask==0],before[-1][mask==0]) and np.array_equal(after[-1][mask==1],targets[mask==1])
        values=base_ctrl.astype('float64').copy()
        if step>=16:values+=.002*np.sin((step-15)*.2+np.arange(16)[:,None]*.7+np.arange(36)[None,:]*.13)
        values=values.astype('float32');values[:,limited]=np.clip(values[:,limited],low[limited],high[limited]);assert np.isfinite(values).all()
        ctrl.append(values);masks.append(mask);resets.append(targets)
        for lane,d in enumerate(states):
            d.ctrl[:]=values[lane];d.qfrc_applied[:]=force[lane];d.xfrc_applied[:]=external[lane]
            mujoco.mj_kinematics(model,d);position=d.geom_xpos.astype('float32');rotation=d.geom_xmat.reshape(118,3,3).astype('float32');_,flags=oracle.evaluate(position,rotation)
            coverage.append(dict(step=step,lane=lane,groups=[g['id'] for g,f in zip(schema['groups'],flags,strict=True) if f]))
            geometry[f'position-{lane}-{step}']=position;geometry[f'rotation-{lane}-{step}']=rotation
            mujoco.mj_step(model,d)
        cpu.append(np.stack([np.r_[d.qpos,d.qvel,d.time] for d in states]))
    schedule=folder/'schedule.npz';reference=folder/'cpu.npz';geo=folder/'geometry.npz'
    np.savez_compressed(schedule,initial=initial,controls=np.stack(ctrl),reset_masks=np.stack(masks),reset_states=np.stack(resets),qfrc_applied=force,xfrc_applied=external)
    np.savez_compressed(reference,state=np.stack(cpu),before_reset=np.stack(before),after_reset=np.stack(after));np.savez_compressed(geo,**geometry)
    for p in (schedule,reference,geo,root/'scene-mjx.mjb',root/'runtime/schema.json'):sources[str(p)]=digest(p)
    write_json(path,dict(passed=True,sources_sha256=sources,initial_cases=CASES,steps=64,environments=1024,distinct_initial_states=16,control_change_start=16,control_amplitude=.002,reset_steps=list(range(24,40))+[48],reset_events=24,reset_lanes=list(range(16)),coverage=coverage,active_groups=sorted({g for r in coverage for g in r['groups']}),native_verified=False,cpu_speedup_verified=False,checked_at=now()))
    print('CONTROL_REFERENCE_PASS',1024,24,sorted({g for r in coverage for g in r['groups']}))

if __name__=='__main__':main()
