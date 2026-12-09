"""Independently replay all CPU continuations and recompute every AABB bit."""
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_cad_coverage import directory


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();r=read_json(folder/'reference.json',{})
    if (folder/'audit.json').exists():raise FileExistsError('Preserve continuation capability audit')
    if not r.get('passed') or len(r.get('trajectories',[]))!=4 or r.get('physics_steps')!=256:raise ValueError('Complete four CPU continuation references required')
    if not closed(r.get('sources_sha256')) or not closed(r.get('recorded_sources_sha256')) \
            or not closed({str(folder/n):sha for n,sha in r.get('outputs_sha256',{}).items()}):raise ValueError('Coverage source/output closure failed')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));schema=read_json(DATA/'decplm/runtime/schema.json');groups=schema['groups']
    with np.load(DATA/'decplm/runtime/initial.npz') as a:geom=a[str(schema['names']['contact.geom'])].copy()
    pairs=np.concatenate([geom[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in groups]);first,second=pairs.T
    if pairs.shape!=(2402,2) or len(groups)!=185:raise ValueError('All original broadphase pairs/groups required')
    bounds=model.geom_aabb.copy();plane=model.geom_type==0;bounds[plane]=0
    with np.load(folder/'continuations.npz') as a:values={k:a[k].copy() for k in a.files}
    initial_shapes={'initial_qpos':(4,57),'initial_qvel':(4,54),'ctrl':(4,36)}
    for name,shape in initial_shapes.items():
        if values[name].shape!=shape:raise ValueError('Incomplete full model seeds')
    missing=set();observations=[];supported=set(r['current_solver_groups'])
    for seed,case in enumerate(r['trajectories']):
        file=DATA/'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f"step-{case['source_physics_step']:05d}.npz"
        if str(file) not in r['recorded_sources_sha256']:raise ValueError('Missing original NPU source seed closure')
        with np.load(file) as a:
            for name,key in [('initial_qpos','before_qpos'),('initial_qvel','before_qvel'),('ctrl','after_ctrl')]:np.testing.assert_array_equal(values[name][seed],a[key])
        data=mujoco.MjData(model);data.qpos[:]=values['initial_qpos'][seed];data.qvel[:]=values['initial_qvel'][seed];data.ctrl[:]=values['ctrl'][seed]
        counts={};first_missing=None
        for index in range(64):
            mujoco.mj_step(model,data)
            for name in ('qpos','qvel','qacc','geom_xpos'):np.testing.assert_array_equal(values[name][seed,index],getattr(data,name))
            rotation=data.geom_xmat.reshape(-1,3,3);position=data.geom_xpos
            np.testing.assert_array_equal(values['geom_xmat'][seed,index],rotation)
            # Independent component-wise construction, not the producer's oracle.
            center=position+rotation[:,:,0]*bounds[:,None,0]+rotation[:,:,1]*bounds[:,None,1]+rotation[:,:,2]*bounds[:,None,2]
            extent=abs(rotation[:,:,0])*bounds[:,None,3]+abs(rotation[:,:,1])*bounds[:,None,4]+abs(rotation[:,:,2])*bounds[:,None,5]
            possible=(abs(center[first]-center[second])-extent[first]-extent[second]<=schema['margin']).all(axis=1)
            normal=rotation[first,:,2]
            gap=np.sum((center[second]-position[first])*normal,axis=1)-np.sum(extent[second]*abs(normal),axis=1)
            possible[plane[first]]=gap[plane[first]]<=schema['margin']
            np.testing.assert_array_equal(values['pairs'][seed,index],possible)
            flags=[];offset=0
            for group in groups:
                stop=offset+group['pair_count'];flags.append(bool(np.any(possible[offset:stop])));offset=stop
            np.testing.assert_array_equal(values['groups'][seed,index],flags)
            active=[group['id'] for group,flag in zip(groups,flags,strict=True) if flag]
            for group in active:counts[group]=counts.get(group,0)+1
            absent=sorted(set(active)-supported);missing.update(absent)
            if absent and first_missing is None:first_missing=dict(index=index,step=index+1,groups=absent)
        if counts!=case['active_group_counts'] or first_missing!=case['first_unsupported'] or sorted(set(counts)-supported)!=case['unsupported_groups']:
            raise AssertionError('Reported continuation capability coverage differs from independent recomputation')
        observations.append(dict(seed=case['seed'],first_unsupported=first_missing,unsupported_groups=sorted(set(counts)-supported)))
    if sorted(missing)!=r['missing_solver_groups']:raise AssertionError('Missing solver group union differs')
    report=dict(passed=True,reference_sha256=digest(folder/'reference.json'),auditor_sha256=digest(__file__),trajectories=4,physics_steps=256,
        original_pairs=2402,original_groups=185,all_cpu_states_exact=True,all_pair_and_group_flags_exact=True,
        missing_solver_groups=sorted(missing),observations=observations,current_native_capability_covers_continuations=not missing,
        native_verified=False,task_success=False,scope='Independent CPU capability audit only; frozen-control continuations are not original-policy episodes or native execution',checked_at=now())
    write_json(folder/'audit.json',report);print('CAD_COVERAGE_AUDIT',report['missing_solver_groups'],flush=True);return report


if __name__=='__main__':audit()
