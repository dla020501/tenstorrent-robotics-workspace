"""Real private-state execution with changing controls and selective device resets."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-body-force-v1';folder.mkdir(parents=True,exist_ok=True);reference=root/'batch16-control-v1';path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve control/reset execution')
    hashes={str(Path(__file__)):digest(__file__)}
    for p in (root/'velocity-body-force-stage-v1/native.json',root/'velocity-body-force-edges-v1/native.json',root/'batch16-com-inertia-v1/audit.json',root/'com-inertia-stage-v1/native.json',root/'com-inertia-edges-v1/native.json',root/'batch16-jacobian-v2/audit.json',root/'batch16-jacobian-fallback-v2/audit.json',root/'constraint-jacobian-v2/native.json',root/'constraint-jacobian-edges-v2/native.json',root/'batch16-jacobian-v1/audit.json',root/'constraint-jacobian-v1/native.json',root/'constraint-jacobian-edges-v1/native.json',root/'batch16-weight-lookup-v1/audit.json',root/'constraint-weight-lookup-v1/native.json',root/'batch16-body-lookup-v1/audit.json',root/'constraint-body-lookup-v2/native.json',root/'batch16-mass-fused-v2/audit.json',root/'mass-factor-native-v3/native.json',root/'mass-factor-edges-v2/native.json',root/'batch16-mass-fused-v1/audit.json',root/'mass-factor-native-v2/native.json',root/'batch16-factor-dma-v1/audit.json',root/'batch16-factor-dma-fallback-v1/audit.json',root/'dd-factor-column-dma-native-v1/native.json',root/'dd-factor-column-dma-adversarial-v1/native.json',root/'batch16-triangular-feedback-v1/audit.json',root/'batch16-triangular-feedback-fallback-v1/audit.json',root/'dd-triangular-feedback-native-v2/native.json',root/'dd-triangular-feedback-adversarial-v1/native.json',root/'batch16-triangular-dma-v1/audit.json',root/'batch16-triangular-dma-fallback-v1/audit.json',root/'dd-triangular-dma-native-v1/native.json',root/'dd-triangular-dma-adversarial-v1/native.json',root/'batch16-preparation-trace-v1/audit.json',root/'batch16-preparation-trace-fallback-v1/audit.json',root/'cached-shared-preparation-trace-v2/native.json',root/'batch16-cached-shared-v1/audit.json',root/'batch16-cached-shared-fallback-v1/audit.json',root/'cached-shared-search-phase-v3/native.json',root/'batch16-velocity-gather-v1/audit.json',root/'velocity-gather-stage-v1/native.json',root/'velocity-static-gather-v1/native.json',root/'batch16-com-gather-v1/audit.json',root/'com-pos-gather-stage-v2/native.json',root/'batch16-shared-dot-v1/audit.json',root/'batch16-shared-dot-fallback-v1/audit.json',root/'shared-dot-search-v1/native.json',root/'batch16-half-search-v1/audit.json',root/'batch16-half-search-fallback-v1/audit.json',root/'dd-search-half-v3/native.json',root/'dd-gather-half-boundaries-v2/native.json',root/'batch16-multikernel-v2/audit.json',root/'collision-multikernel-v6/native.json',root/'dd-solve-broadcast-native-v1/native.json',root/'dd-solve-broadcast-adversarial-v1/native.json',root/'collision-assembly-trace-v3/native.json',root/'collision-raw-v1/native.json',root/'constraint-ancestry-v2/native.json',root/'constraint-root-com-v1/native.json',root/'batch16-split-assembly-v2/audit.json',root/'batch16-zero-product-v2/audit.json',root/'newton-fp64-v1/native-split-assembly-v2.json',root/'dd-parallel-search-v2/native.json',reference/'reference.json',root/'batch16-distinct-v5/proof.json',root/'batch16-control-extra-v1/audit.json',root/'newton-fp64-iteration-v1/audit.json',root/'newton-fp64-iteration-v1/adapter-native.json',root/'crb-fp64-v1/native-v3.json',root/'newton-fp64-v1/native-sparse-v1.json',root/'newton-fp64-v1/native-active-v1.json',root/'batch16-control-v10/audit.json',root/'newton-fp64-search-v1/native-parallel-v4.json',root/'newton-fp64-search-v1/native-sparse-v1.json',root/'newton-fp64-search-v1/native-active-v1.json',root/'newton-fp64-search-v1/native-affine-v1.json',root/'batch16-control-v4/audit.json'):
        a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
    for name in ('mujoco_dd_factor_dma_direction_runtime_v1.py','mujoco_dd_feedback_direction_runtime_v1.py','mujoco_dd_dma_direction_runtime_v1.py','mujoco_search_preparation_trace_runtime_v1.py','mujoco_batch16_world_dd_broadcast_v1.py','mujoco_dd_broadcast_direction_runtime_v1.py','mujoco_batch16_world_assembly_trace_v2.py','mujoco_batch16_world_raw_collision_v1.py','mujoco_batch16_world_ancestry_v1.py','mujoco_batch16_world_contact_reuse_v1.py','mujoco_contact_reuse_runtime_v1.py','mujoco_batch16_world_root_com_v1.py','mujoco_batch16_world_body_force_v1.py','mujoco_batch16_world_active_linear.py','mujoco_batch16_world_affine_search.py','mujoco_batch16_world_active_search.py','mujoco_batch16_world_sparse_search.py','mujoco_batch16_world_sparse_newton.py','mujoco_batch16_world_fp64_crb.py','mujoco_batch16_world_fp64_newton.py','mujoco_batch16_fp64_solver.py','mujoco_batch_collision_runtime_v5.py'):
        p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
    with np.load(reference/'schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    initial=schedule['initial'];report=dict(state='running',passed=False,sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,cpu_speedup_verified=False,complete_batched_physics_verified=False);device=world=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch16_world_body_force_v1 import BatchWorld
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            def state():return tt.to_torch(world.integrator.state).numpy().copy().view('float64')
            inputs=[upload(schedule['controls'][0]),upload(schedule['qfrc_applied']),upload(schedule['xfrc_applied'])]
            with np.load(root/'batch-dynamics-v1/parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            world=BatchWorld(device,utils,initial,parameters)
            with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world.prepare(inputs)
            previous=initial.copy()
            for step in range(64):
                mask=schedule['reset_masks'][step];before=state();assert before.tobytes()==previous.tobytes()
                if mask.any():
                    with device_only(utils):world.integrator.reset(schedule['reset_states'][step],mask.tolist())
                after=state();assert after[mask==0].tobytes()==before[mask==0].tobytes() and after[mask==1].tobytes()==schedule['reset_states'][step][mask==1].tobytes()
                temporary=upload(schedule['controls'][step]);tt.copy(temporary,inputs[0]);del temporary
                with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world(inputs)
                previous=state();assert np.isfinite(previous).all();ctrl=tt.to_torch(inputs[0]).numpy().copy();assert ctrl.tobytes()==schedule['controls'][step].tobytes()
                with np.load(root/'batch16-control-v11'/f'step-{step}.npz') as z:reference_difference=float(abs(previous-z['state']).max())
                file=f'step-{step}.npz';np.savez_compressed(folder/file,state=previous,before_reset=before,after_reset=after,reset_mask=mask,controls=ctrl,iterations=world.iterations,full_mask=np.asarray(world.mask),groups=np.asarray(world.flags).reshape(16,185))
                report['records'].append(dict(step=step,file=file,sha256=digest(folder/file),maximum_difference_from_v11=reference_difference));write_json(path,report)
                if step%8==0:print('CONTROL_NATIVE',step,flush=True)
            assert world.contact_reuse['reused']==64 and world.contact_reuse['pending'] is None
            report.update(contact_reuse_count=world.contact_reuse['reused'],dd_candidate_search=True,reassociated_search=True,state='executed',passed=True,batch_size=16,steps=64,environments=1024,reset_events=int(schedule['reset_masks'].sum()),trace_replays=[p.replays for p in world.traced_programs])
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if world is not None:
                    for p in world.traced_programs:
                        if p.trace is not None:tt.release_trace(device,p.trace)
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
