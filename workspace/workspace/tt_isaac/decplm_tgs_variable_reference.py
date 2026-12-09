"""Full-scene CPU bring-up of variable TGS phases and final velocity sweeps.

The eight source-scene systems are independently initialized. Their witnesses,
mass and materials are sealed existing fixtures; this is not a native run,
continuous trajectory, actual Kit binding, or SDK recursive/batching proof.
"""
import ctypes
import os
from pathlib import Path
import traceback

import numpy as np

from .storage import DATA, ROOT, read_json, write_json, now
from .decplm_parameter_world import digest


def run():
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    import mujoco
    from . import jax_tgs_variable_frame as variable
    from . import jax_tgs_island as island
    from . import jax_tgs_manager as manager
    from . import physx_tgs_island_oracle as cpp
    from . import physx_tgs_row_oracle as rows
    from . import physx_tgs_schedule_oracle as schedule
    from .decplm_tgs_island_reference import checked_reference, prepare_reference

    root = DATA/'decplm'
    previous = root/'tgs-island'
    reference = checked_reference(previous)
    directory = root/'tgs-variable-frame'
    directory.mkdir(exist_ok=True)
    report = dict(state='checking',passed=False,started_at=now(),schedule_cases=[],scene_cases=[],
        native_iteration_runtime_verified=False,actual_kit_parameter_binding_verified=False,
        complete_physx_tgs_verified=False,task_success_verified=False,
        scope='CPU numeric variable-iteration adapter over eight full original 54-DoF systems; recorded witnesses and numeric parameters, no SDK recursive/batching equivalence or continuous policy evaluation')
    path = directory/'reference.json'
    write_json(path, report)
    try:
        m = mujoco.MjModel.from_binary_path(str(root/'interval-wrenches/connected/properties.mjb'))
        frames = {name:jax.jit(fn) for name,fn in manager.frame_functions(m).items()}
        phase = jax.jit(variable.phase)
        advance = jax.jit(variable.advance_function(m))
        prepare = jax.jit(manager.prepare_function())
        solve = jax.jit(island.manager_step)
        # Generated TTNN joint programs emit individual float32 operations.
        # CPU XLA fusion differs at the new smaller subDt; the preserved
        # diagnosis reproduces all six C++ outputs exactly without fusion.
        # Keep the original numerical gate and explicitly test separate ops.
        # Native rounding still needs its own hardware verification.
        joints_fn = island.joint_function(m)
        diagnostic=read_json(directory/'rounding-diagnostic.json',{})
        if not (diagnostic.get('diagnosis_verified') and diagnostic.get('joint_source_sha256')==digest(Path(island.__file__))):
            raise ValueError('Require preserved same-input CPU fusion diagnosis')
        report['cpu_joint_execution']='Separate float32 operations; CPU XLA fused result fails the unchanged gate; see preserved rounding-diagnostic.json'
        lib, report['cpp_oracle'] = cpp.build(directory/'cpp-oracle')
        row_lib, _ = rows.build(directory/'row-oracle')
        # Load the sealed existing patch oracle read-only. No completed proof
        # or source-bound live worker module is rebuilt or overwritten.
        patch_path = root/'tgs-contact/cpp-oracle/libpatch_oracle.so'
        patch_lib = ctypes.CDLL(str(patch_path))
        patch_lib.prepare_patch.argtypes = [ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,
            ctypes.c_int]+[ctypes.c_void_p]*5
        patch_lib.prepare_patch.restype = None
        schedule_lib, report['schedule_oracle'] = schedule.build(directory/'schedule-oracle')
        total_dt = np.array(.005,np.float32)
        for pos,vel in ((1,0),(4,0),(4,1),(16,1),(2,3)):
            for contacts in (0,1):
                events = schedule.record(schedule_lib,pos,vel,contacts)
                for actor in (0,1):
                    recorded = events[(events[:,1]==actor)&np.isin(events[:,0],[1,2])]
                    assert len(recorded)==pos+vel
                    for i,event in enumerate(recorded):
                        p = {k:np.asarray(v) for k,v in phase(np.array([pos,vel],np.float32),total_dt,np.array(i,np.float32)).items()}
                        np.testing.assert_allclose(p['joint_settings'][0],event[2],rtol=0,atol=1e-9)
                        np.testing.assert_allclose(p['elapsed'],event[3],rtol=0,atol=2e-9)
                        assert p['position']==(event[0]==1) and p['velocity']==(event[0]==2)
                        assert p['advance_dt']==(event[2] if event[0]==1 else 0.)
                    # Each articulation advances exactly the position count;
                    # its final velocity sweeps follow saveVelocityTGS.
                    assert sum((events[:,0]==6)&(events[:,1]==actor))==pos
                    save = np.flatnonzero((events[:,0]==7)&(events[:,1]==actor))[0]
                    assert not np.any((events[save+1:,0]==6)&(events[save+1:,1]==actor))
                if contacts:
                    external = events[np.isin(events[:,0],[12,13,14])]
                    assert len(external)==pos+vel
                    for i,event in enumerate(external):
                        p = {k:np.asarray(v) for k,v in phase(np.array([pos,vel],np.float32),total_dt,np.array(i,np.float32)).items()}
                        np.testing.assert_allclose(p['elapsed'],event[3],rtol=0,atol=2e-9)
                        if event[0]!=14:np.testing.assert_equal(p['normal_min_penetration'],event[4])
                report['schedule_cases'].append(dict(position=pos,velocity=vel,contact_batches=contacts,events=len(events),passed=True))

        schema_path = root/'tgs-source-bindings/documented-defaults.json'
        schema = read_json(schema_path)
        counts = np.array([schema['documented_payload_position_iterations'],schema['documented_payload_velocity_iterations']],np.float32)
        if not np.array_equal(counts,[16,1]):raise ValueError('Documented candidate counts changed; review numeric scope')
        report['candidate_counts'] = counts.tolist()
        report['count_scope'] = 'Explicit whole-scene 16/1 numeric batch; not proof that actual SDK batches disconnected actors together'
        inputs = [Path(__file__),Path(variable.__file__),Path(schedule.__file__),
            Path(island.__file__),Path(manager.__file__),Path(cpp.__file__),Path(rows.__file__),
            previous/'reference.json',schema_path,patch_path,directory/'rounding-diagnostic.json',root/'interval-wrenches/connected/properties.mjb',
            ROOT/'third_party/PhysX-5.4.2/physx/source/lowleveldynamics/src/DyTGSDynamics.cpp']
        inputs.extend(previous/name for name in reference['fixtures_sha256'])
        report['inputs_sha256'] = {str(p):digest(p) for p in inputs}
        fixtures = []
        velocity_changes = []
        for entry in reference['scene_cases']:
            case = entry['case']
            with np.load(previous/f'frame-{case}.npz') as a:f={k:a[k].copy() for k in a.files}
            config = f['config'].copy()
            config[1] = total_dt/counts[0]
            config[2] = 2./np.sqrt(counts[0])
            qpos = f['qpos'].copy();qvel = f['free_velocity'].copy()
            motion = np.zeros(54,np.float32);clock = np.array(0.,np.float32)
            drive = np.zeros(36,np.float32);low=drive.copy();high=drive.copy()
            impulse = np.zeros(54,np.float64);prepared=[]
            for item in entry['managers']:
                with np.load(previous/item['file']) as a:args=[a['input.'+str(i)].copy() for i in range(12)]
                args[11][1:3] = config[1:3]
                actual = [np.asarray(x) for x in prepare(*args)]
                expected = prepare_reference(patch_lib,row_lib,*args)
                for name,x,y in zip(manager.PREPARED,actual,expected):
                    np.testing.assert_allclose(x,y,rtol=3e-5,atol=3e-5,err_msg=f'16/1 prep {case}/{name}')
                prepared.append(dict(actual=actual,expected=expected,normal=np.zeros((4,4),np.float32),friction=np.zeros((4,2,2),np.float32)))
            joint = [np.asarray(x) for x in frames['joint_prepare'](f['inverse'],f['cfm'],qpos,f['ctrl'],f['stiffness'],f['damping'],config)]
            # Recompute and independently compare the force-drive descriptors
            # with the candidate subDt, including nonzero authored arm gains.
            from .jax_implicit_drive import specification
            spec = specification(m)
            hinges=np.flatnonzero(m.jnt_type==3);dofs=m.jnt_dofadr[hinges]
            arm_acts=list(spec['actuators']);arms=m.actuator_trnid[arm_acts,0]
            mapping=np.array([[float(j==k) for k in arms] for j in hinges],np.float32)
            acts=[int(np.flatnonzero(m.actuator_trnid[:,0]==j)[0]) for j in hinges]
            error=f['ctrl'][acts]-qpos[m.jnt_qposadr[hinges]]
            values=np.c_[mapping@f['stiffness'],mapping@f['damping'],np.full(36,config[1]),np.full(36,total_dt),
                np.diag(f['inverse'])[dofs],error,np.zeros(36)].astype(np.float32)
            np.testing.assert_allclose(joint[0],cpp.drive(lib,values),rtol=2e-6,atol=2e-6)
            max_velocity_error=0.;max_position_error=0.
            before_velocity=None
            for i in range(int(counts.sum())):
                p={k:np.asarray(v) for k,v in phase(counts,total_dt,np.array(i,np.float32)).items()}
                if p['velocity']:
                    before_velocity=(qpos.copy(),motion.copy(),clock.copy(),qvel.copy(),drive.copy())
                for item in prepared:
                    a=item['actual'];e=item['expected'];settings=e[11].copy()
                    settings[:,1]=p['normal_min_penetration'];settings[:,2]=p['elapsed']
                    body_motion=np.einsum('bin,n->bi',a[10],motion)
                    args=[qvel,f['inverse'],a[10],*a[:7],item['normal'],item['friction'],body_motion,settings]
                    got=[np.asarray(x) for x in solve(*args)]
                    # Row preparation has its own independent C++ comparison
                    # above. Test the solver with IDENTICAL prepared rows;
                    # separately rounded prep inputs can magnify near a branch.
                    want=cpp.manager(lib,qvel,f['mass'],a[10],*a[:7],item['normal'],item['friction'],body_motion,settings)
                    for j,(x,y) in enumerate(zip(got,want)):
                        np.testing.assert_allclose(x,y,rtol=5e-5,atol=5e-5,err_msg=f'case{case}/phase{i}/manager output{j}')
                    max_velocity_error=max(max_velocity_error,float(abs(got[0]-want[0]).max()))
                    qvel=got[0];item['normal']=got[1];item['friction']=got[2];impulse+=got[4]
                args=[qvel,f['inverse'],*joint, np.asarray(frames['joint_motion'](motion)),drive,low,high,p['joint_settings']]
                got=[np.asarray(x) for x in joints_fn(*args)];want=cpp.joint(lib,m,*args)
                if any(not np.allclose(x,y,rtol=5e-5,atol=5e-5) for x,y in zip(got,want)):
                    diagnostic=directory/f'failed-joint-{case}-{i}.npz'
                    np.savez(diagnostic,**{'input.'+str(j):v for j,v in enumerate(args)},
                        **{'actual.'+str(j):v for j,v in enumerate(got)},
                        **{'expected.'+str(j):v for j,v in enumerate(want)})
                    report['failing_joint_fixture']=dict(file=diagnostic.name,sha256=digest(diagnostic),case=case,phase=i,
                        sub_dt=float(config[1]),existing_rtol=5e-5,existing_atol=5e-5)
                for j,(x,y) in enumerate(zip(got,want)):
                    np.testing.assert_allclose(x,y,rtol=5e-5,atol=5e-5,err_msg=f'case{case}/phase{i}/joint output{j}')
                impulse+=got[4];qvel,drive,low,high=got[:4]
                expected=qpos.astype(np.float64).copy()
                mujoco.mj_integratePos(m,expected,qvel.astype(np.float64),float(p['advance_dt']))
                qpos,clock,motion=[np.asarray(x) for x in advance(qpos,qvel,clock,motion,p['advance_dt'])]
                np.testing.assert_allclose(qpos,expected,rtol=2e-6,atol=2e-6)
                max_position_error=max(max_position_error,float(abs(qpos-expected).max()))
                if p['velocity']:
                    for x,y in zip((qpos,motion,clock,drive),(before_velocity[0],before_velocity[1],before_velocity[2],before_velocity[4])):
                        np.testing.assert_array_equal(x,y)
            np.testing.assert_allclose(clock,total_dt,rtol=0,atol=2e-9)
            residual=f['mass']@(qvel-f['free_velocity'])-impulse
            balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(impulse)))
            if balance>=1e-4:raise AssertionError('Variable frame violates whole-system impulse balance')
            change=float(abs(qvel-before_velocity[3]).max());velocity_changes.append(change)
            name=f'frame-{case}.npz'
            np.savez(directory/name,qpos=qpos,qvel=qvel,motion=motion,drive=drive,low=low,high=high,impulse=impulse,
                before_velocity_qpos=before_velocity[0],before_velocity_qvel=before_velocity[3],counts=counts)
            fixtures.append(name)
            report['scene_cases'].append(dict(case=case,passed=True,full_scene_dofs=54,managers=len(prepared),
                position_substeps=int(counts[0]),velocity_sweeps=int(counts[1]),
                final_velocity_phase_pose_motion_clock_drive_unchanged=True,final_velocity_change=change,
                max_same_input_manager_velocity_error=max_velocity_error,max_integrated_position_error=max_position_error,
                whole_frame_impulse_relative_residual=balance))
            write_json(path,report)
            print('VARIABLE_FULL_SCENE',case,change,balance,flush=True)
        if not any(change>1e-6 for change in velocity_changes):raise AssertionError('Final velocity solve was never exercised')
        with np.load(previous/'frame-0.npz') as a:f={k:a[k].copy() for k in a.files}
        hlo=str(phase.lower(counts,total_dt,np.array(0.,np.float32)).compiler_ir(dialect='stablehlo'))
        hlo+='\n'+str(advance.lower(f['qpos'],f['free_velocity'],np.array(0.,np.float32),np.zeros(54,np.float32),np.array(.0003125,np.float32)).compiler_ir(dialect='stablehlo'))
        if 'stablehlo.gather' in hlo:raise ValueError('Unsupported gather in variable frame primitives')
        (directory/'variable-frame.stablehlo.mlir').write_text(hlo)
        report.update(state='checked',passed=True,cpu_variable_full_scene_systems_verified=True,
            final_velocity_without_pose_advance_verified=True,fixtures_sha256={name:digest(directory/name) for name in fixtures})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        report['checked_at']=now();write_json(path,report)
    return report


if __name__=='__main__':
    result=run();print(dict(passed=result['passed'],schedules=len(result['schedule_cases']),full_scene_systems=len(result['scene_cases'])))
