"""Live device contact-to-solver pipeline over distinct original full-scene inputs."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-solver-opt-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve live batch solver attempt')
    sources={}
    for name in ('batch-constraints-v2','batch-newton-v1'):
        p=root/name/'audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
    for p in [Path(__file__),*[ROOT/'tt_isaac'/name for name in ('mujoco_batch_contact_solver_v2.py','mujoco_batch_newton_fused.py','mujoco_batch16_contact_solver.py','mujoco_batch_material_runtime_v2.py','kernels/mujoco_batch_material_reader_v2.cpp','kernels/mujoco_batch_force_expand_reader_v2.cpp')]]:sources[str(p)]=digest(p)
    for proofpath in (root/'batch-newton-exact-linear-v1/audit.json',root/'parallel-newton-direction-v1/audit.json',root/'parallel-newton-direction-v1/timing.json'):
        proof=read_json(proofpath);assert proof['passed'] and closed(proof['sources_sha256']);sources.update(proof['sources_sha256']);sources[str(proofpath)]=digest(proofpath)
    p=root/'constraint-exact-v1/export.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256']);sources.update(proof['sources_sha256']);sources.update(proof['outputs_sha256']);sources[str(p)]=digest(p)
    p=root/'batch-newton-parallel-direction-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources.update(proof['sources_sha256']);sources[str(p)]=digest(p)
    p=folder/'export.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256']);sources.update(proof['sources_sha256']);sources.update(proof['outputs_sha256']);sources[str(p)]=digest(p)
    p=root/'batch-newton-constraint-exact-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources.update(proof['sources_sha256']);sources[str(p)]=digest(p)
    for name in ('batch16-constraints-v1','batch16-newton-v1'):
        p=root/name/'reference.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources.update(proof['sources_sha256']);sources[str(p)]=digest(p)
    report=dict(state='initializing',passed=False,pid=os.getpid(),batches=[],boundaries=[],batch_size=16,sources_sha256=sources,trace_allocation_tracking=True,physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False);device=solver=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch16_contact_solver import BatchContactSolver
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            with np.load(root/'preconstraint-gather-v1/metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
            solver=BatchContactSolver(device,utils,metadata)
            schema=read_json(DATA/'decplm/runtime/schema.json');full=root/'allrows-solver-v2';specs=read_json(root/'batch16-constraints-v1/reference.json')['batches'];reference=read_json(full/'reference.json')
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            batches=[]
            for spec in specs:
                values=[];core=[]
                for case in spec['cases']:
                    with np.load(full/f'case-{case}-constraint-inputs.npz') as a:values.append([a[str(schema['names'][k])].copy() for k in ('qpos','qvel','subtree_com','cdof','contact.dist','contact.pos','contact.frame')])
                    with np.load(full/f'case-{case}-newton-inputs.npz') as a:core.append([a[str(i)].copy() for i in range(4)])
                batches.append(([upload(np.stack([v[i] for v in values])) for i in range(7)],[upload(np.stack([v[i] for v in core])) for i in range(4)]))
            with device_only(utils):
                for values,core in batches:solver.arguments(values);solver.material.gather();solver.material.expand(solver.zero[0])
                solver.prepare(*batches[0]);solver.capture()
            for spec,(values,core) in zip(specs,batches,strict=True):
                # Observer only records validation outputs. It cannot feed CPU state back to physics.
                histories=[[] for _ in range(6)];done_history=[]
                # Physics execution retains its guard; validation is after the complete solve.
                with device_only(utils,allow_control_vector=16):out,force,constraints,counts=solver.solve(values,core)
                actual={str(k):ttnn.to_torch(v).numpy().copy() for k,v in enumerate(out)}
                actual.update(expanded_force=ttnn.to_torch(force).numpy().copy(),friction=ttnn.to_torch(solver.material.friction).numpy().copy(),mapping=ttnn.to_torch(solver.contacts.mapping).numpy().copy(),status=ttnn.to_torch(solver.material.status).numpy().copy(),contact_status=ttnn.to_torch(solver.contacts.status).numpy().copy(),iterations=counts)
                actual.update({k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('efc_J','efc_D','efc_aref'),constraints,strict=True)})
                np.savez_compressed(folder/f"batch-v2-{spec['start']}.npz",**actual)
                errors=[]
                for env,case in enumerate(spec['cases']):
                    with np.load(full/f'case-{case}-newton-reference.npz') as a:
                        error=float(abs(actual['0'][env]-a['0']).max());np.testing.assert_allclose(actual['0'][env],a['0'],rtol=1e-4,atol=1e-2);np.testing.assert_allclose(actual['expanded_force'][env],a['1'],rtol=1e-4,atol=1e-2)
                    budget=reference['cases'][case]['max_c_qacc_error']
                    if budget is not None and (error+budget)*.005>=1e-3:raise ValueError('Original conservative C velocity budget exceeded')
                    errors.append(error)
                report['batches'].append(dict(start=spec['start'],cases=spec['cases'],passed=True,iterations=counts.tolist(),acceleration_errors=errors));report['state']='running';write_json(path,report)
                print('BATCH_CONTACT_SOLVER_NATIVE',spec['start'],counts.tolist(),errors,flush=True)
            report.update(state='checked',passed=True,constraint_replays=solver.constraints.replays,fused_replays=solver.iteration.replays,outputs_sha256={p.name:digest(p) for p in folder.glob('batch-v2-*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if solver is not None:
                    for p in solver.programs:
                        if p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
