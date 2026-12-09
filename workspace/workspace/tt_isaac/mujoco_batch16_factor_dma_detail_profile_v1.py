"""Real private-state execution with changing controls and selective device resets."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


class Measured:
 def __init__(self,name,function,tt,device,records):self.name,self.function,self.tt,self.device,self.records=name,function,tt,device,records
 def __getattr__(self,name):return getattr(self.function,name)
 def __call__(self,*args,**kwargs):
  self.tt.synchronize_device(self.device);start=time.perf_counter_ns();value=self.function(*args,**kwargs);self.tt.synchronize_device(self.device);self.records.setdefault(self.name,[]).append((time.perf_counter_ns()-start)*1e-9);return value

def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-factor-dma-detail-profile-v1';folder.mkdir(parents=True,exist_ok=True);reference=root/'batch16-control-v1';path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve control/reset execution')
    hashes={str(Path(__file__)):digest(__file__)}
    for p in (root/'batch16-factor-dma-v1/audit.json',root/'batch16-factor-dma-timing-v1/audit.json',root/'batch16-split-assembly-v2/audit.json',root/'batch16-split-assembly-timing-v2/audit.json',root/'batch16-zero-product-v2/audit.json',root/'newton-fp64-v1/native-split-assembly-v2.json',root/'dd-parallel-search-v2/native.json',reference/'reference.json',root/'batch16-distinct-v5/proof.json',root/'batch16-control-extra-v1/audit.json',root/'newton-fp64-iteration-v1/audit.json',root/'newton-fp64-iteration-v1/adapter-native.json',root/'crb-fp64-v1/native-v3.json',root/'newton-fp64-v1/native-sparse-v1.json',root/'newton-fp64-v1/native-active-v1.json',root/'batch16-control-v10/audit.json',root/'newton-fp64-search-v1/native-parallel-v4.json',root/'newton-fp64-search-v1/native-sparse-v1.json',root/'newton-fp64-search-v1/native-active-v1.json',root/'newton-fp64-search-v1/native-affine-v1.json',root/'batch16-control-v4/audit.json'):
        a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
    for name in ('mujoco_batch16_world_factor_dma_v1.py','mujoco_batch16_world_active_linear.py','mujoco_batch16_world_affine_search.py','mujoco_batch16_world_active_search.py','mujoco_batch16_world_sparse_search.py','mujoco_batch16_world_sparse_newton.py','mujoco_batch16_world_fp64_crb.py','mujoco_batch16_world_fp64_newton.py','mujoco_batch16_fp64_solver.py','mujoco_batch_collision_runtime_v5.py'):
        p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
    with np.load(reference/'schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    initial=schedule['initial'];report=dict(state='running',passed=False,sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,cpu_speedup_verified=False,complete_batched_physics_verified=False);device=world=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch16_world_factor_dma_v1 import BatchWorld
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            def state():return tt.to_torch(world.integrator.state).numpy().copy().view('float64')
            inputs=[upload(schedule['controls'][0]),upload(schedule['qfrc_applied']),upload(schedule['xfrc_applied'])]
            with np.load(root/'batch-dynamics-v1/parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            world=BatchWorld(device,utils,initial,parameters)
            with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world.prepare(inputs)
            phases={};nested={};whole=[];d=world.dynamics
            for name,program in list(d.programs.items()):
                if name!='fwd_actuation':d.programs[name]=Measured('dynamics/'+name,program,tt,device,phases)
            for name in ('fk','read_velocity','actuation','mass'):setattr(d,name,Measured('dynamics/'+name,getattr(d,name),tt,device,phases))
            for name in ('collision','implicit','integrator'):setattr(world,name,Measured(name,getattr(world,name),tt,device,phases))
            compact=world.solver.compact
            for name in ('constraints','iteration','contacts'):setattr(compact,name,Measured('solver/'+name,getattr(compact,name),tt,device,nested))
            compact.iteration.function.setup=Measured('solver/setup',compact.iteration.function.setup,tt,device,nested)
            compact.material.gather=Measured('solver/material_gather',compact.material.gather,tt,device,nested);compact.material.expand=Measured('solver/force_expand',compact.material.expand,tt,device,nested)
            collision=world.collision.function
            for name in ('broadphase','assemble'):setattr(collision,name,Measured('collision/'+name,getattr(collision,name),tt,device,nested))
            collision.scheduler.run=Measured('collision/scheduled_narrowphase',collision.scheduler.run,tt,device,nested)
            world.solver.solve=Measured('contact_solver',world.solver.solve,tt,device,phases)
            previous=initial.copy()
            for step in range(64):
                mask=schedule['reset_masks'][step];before=state();assert before.tobytes()==previous.tobytes()
                if mask.any():
                    with device_only(utils):world.integrator.reset(schedule['reset_states'][step],mask.tolist())
                after=state();assert after[mask==0].tobytes()==before[mask==0].tobytes() and after[mask==1].tobytes()==schedule['reset_states'][step][mask==1].tobytes()
                temporary=upload(schedule['controls'][step]);tt.copy(temporary,inputs[0]);del temporary
                tt.synchronize_device(device);start=time.perf_counter_ns()
                with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world(inputs)
                tt.synchronize_device(device);whole.append((time.perf_counter_ns()-start)*1e-9)
                previous=state();assert np.isfinite(previous).all();ctrl=tt.to_torch(inputs[0]).numpy().copy();assert ctrl.tobytes()==schedule['controls'][step].tobytes()
                with np.load(root/'batch16-factor-dma-v1'/f'step-{step}.npz') as z:reference_difference=float(abs(previous-z['state']).max());np.testing.assert_array_equal(previous,z['state'])
                file=f'step-{step}.npz';np.savez_compressed(folder/file,state=previous,before_reset=before,after_reset=after,reset_mask=mask,controls=ctrl,iterations=world.iterations,full_mask=np.asarray(world.mask),groups=np.asarray(world.flags).reshape(16,185))
                report['records'].append(dict(step=step,file=file,sha256=digest(folder/file),maximum_difference_from_factor_dma_v1=reference_difference));write_json(path,report)
                if step%8==0:print('CONTROL_NATIVE',step,flush=True)
            summarize=lambda values:{k:dict(calls=len(v),seconds=sum(v),mean_seconds=float(np.mean(v)),samples=v) for k,v in values.items()}
            assert all(len(v)==64 for v in phases.values())
            accounted=sum(sum(v) for v in phases.values());assert 0<accounted<=sum(whole)
            report.update(phases=summarize(phases),nested_phases=summarize(nested),whole_seconds=sum(whole),unattributed_seconds=sum(whole)-accounted,scope='Synchronized controlled/reset64x16 diagnostic; phases include host and device, nested phases overlap parents. Every state bit-exact to original-C-audited factor_dma_v1. Not matched throughput.')
            print('DETAIL_PHASES',sorted([(k,sum(v)) for k,v in phases.items()],key=lambda x:-x[1]),flush=True)
            print('DETAIL_NESTED',sorted([(k,sum(v)) for k,v in nested.items()],key=lambda x:-x[1]),flush=True)
            report.update(dd_candidate_search=True,reassociated_search=True,state='executed',passed=True,batch_size=16,steps=64,environments=1024,reset_events=int(schedule['reset_masks'].sum()),trace_replays=[p.replays for p in world.traced_programs])
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if world is not None:
                    for p in world.traced_programs:
                        if p.trace is not None:tt.release_trace(device,p.trace)
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
