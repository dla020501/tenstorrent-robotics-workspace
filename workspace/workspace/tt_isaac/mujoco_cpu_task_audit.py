"""Independently recompute CPU-reference geometry/predicates and interface parity."""
import numpy as np
from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_cpu_task_reference import directory


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    folder=directory();r=read_json(folder/'reference.json');path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve CPU task reference audit')
    if not r.get('passed') or r.get('state')!='finished' or r.get('controls')!=750 or r.get('physics_steps')!=3000:
        raise ValueError('Require complete independent CPU episode')
    for p,sha in r['sources_sha256'].items():
        if digest(p)!=sha:raise ValueError('CPU reference source changed')
    for name,key in [('trajectory.npz','output_sha256'),('trajectory.json','trajectory_sha256'),('initial.npz','initial_sha256')]:
        if digest(folder/name)!=r[key]:raise ValueError('CPU reference output changed')
    with np.load(folder/'trajectory.npz') as a:arrays={k:a[k].copy() for k in a.files}
    rows=read_json(folder/'trajectory.json')
    if len(rows)!=750 or any(len(v)!=750 or not np.isfinite(v).all() for v in arrays.values()):raise ValueError('Incomplete/nonfinite independent CPU trajectory')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=mujoco.MjData(model)
    geom=model.geom('payload_box').id;payload=model.body('payload').id
    # Independent corner enumeration, rather than the producer's support formula.
    from itertools import product
    corners=np.asarray(list(product((-1.,1.),repeat=3)))*model.geom_size[geom]
    with np.load(folder/'initial.npz') as a:initial={k:a[k].copy() for k in a.files}
    data.qpos[:]=initial['qpos'];mujoco.mj_kinematics(model,data);origin=data.geom_xpos[geom,:2].copy()
    random=np.random.default_rng(42);next_resample=float(random.uniform(3,10));command=np.array([0.,0.,0.,.2])
    held=0.;maximum=0.;events={};success=dict(pinch_success=False,lift_success=False,move_success=False,task_success=False)
    max_error=dict(bottom=0.,center=0.,hold=0.,projection=0.);native_inputs={};interface={n:0. for n in ('qpos','qvel','upper_input','lower_input','upper_output','lower_output')}
    for index,row in enumerate(rows):
        if row['control']!=index+1 or row['simulation_seconds']!=(index+1)*.02:raise ValueError('Missing CPU control boundary')
        data.qpos[:]=arrays['qpos'][index];mujoco.mj_kinematics(model,data)
        world_corners=corners@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]
        bottom=float(world_corners[:,2].min());center=data.geom_xpos[geom,:2]
        time=(index+1)*.02
        if index*.02>=5:command[0]=.15
        if time>=next_resample:command=np.array([0.,0.,0.,.2]);next_resample=time+float(random.uniform(3,10))
        velocity=data.xmat[payload].reshape(3,3)@np.r_[command[:2],0.];speed=float(np.linalg.norm(velocity[:2]))
        projection=float((center-origin)@velocity[:2]/speed) if speed>1e-8 else 0.
        force=arrays['forces'][index];np.testing.assert_array_equal(force,row['pad_box_force_newtons'])
        pinch=bool(np.all(force>=.1));held=held+.02 if pinch and bottom>.08 else 0.;maximum=max(maximum,held)
        flags=dict(pinch_success=pinch,lift_success=held>=.5,move_success=bool(held>=.5 and speed>1e-8 and projection>=.1))
        flags['task_success']=flags['lift_success'] and flags['move_success']
        for name,flag in flags.items():
            if flag and name not in events:events[name]=time
            success[name]|=flag
        errors=dict(bottom=abs(bottom-row['box_bottom_height']),center=float(abs(center-row['box_xy']).max()),
            hold=abs(held-row['lift_hold_seconds']),projection=abs(projection-row['commanded_xy_projection_m']))
        for name,error in errors.items():max_error[name]=max(max_error[name],error)
        if max(errors.values())>1e-10:raise AssertionError('CPU reference geometry/predicate record differs from independent recomputation')
        if index<20:
            file=DATA/'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731'/f'policy-{index+1:05d}.npz';native_inputs[str(file)]=digest(file)
            with np.load(file) as a:
                for name in interface:
                    interface[name]=max(interface[name],float(abs(arrays[name][index]-a[name]).max()))
    if success!=r['reference_task_predicates'] or events!=r['events_seconds']:raise ValueError('CPU reference task predicates disagree')
    # Separate trajectories agree in the initial interval; this is not a
    # full-episode bit-equivalence or a claim that the CPU episode drove NPU.
    if interface['qpos']>=1e-4 or interface['qvel']>=1e-3 or max(interface[n] for n in ('upper_input','lower_input','upper_output','lower_output'))>=1e-4:
        raise AssertionError('Independent reference interfaces diverge in initial20 controls')
    report=dict(passed=True,reference_sha256=digest(folder/'reference.json'),auditor_sha256=digest(__file__),
        native_comparison_sources_sha256=native_inputs,controls=750,physics_steps=3000,
        geometry_predicates_recomputed=True,maximum_geometry_error=max_error,initial_interface_controls=20,initial_interface_maximum_errors=interface,
        reference_task_predicates=success,maximum_lift_hold_seconds=maximum,lift_retained_to_episode_end=held>=.5,
        cpu_reference_task_success=bool(success['task_success'] and held>=.5),npu_task_success=False,task_success=False,
        scope='Read-only CPU reference audit; initial-interface comparison plus independent C geometry for750 saved CPU controls; no NPU full-task credit',checked_at=now())
    write_json(path,report);print('CPU_TASK_REFERENCE_AUDIT',report,flush=True);return report


if __name__=='__main__':audit()
