"""Synchronized phase attribution for the verified warm full-batch path.

Diagnostic synchronization changes overhead; this is not the throughput trial.
"""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_world_articulated_exact_timing import directory,fixtures


class Measured:
    def __init__(self,name,function,tt,device,records):self.name,self.function,self.tt,self.device,self.records=name,function,tt,device,records
    def __getattr__(self,name):return getattr(self.function,name)
    def __call__(self,*args,**kwargs):
        self.tt.synchronize_device(self.device);begin=time.perf_counter_ns();value=self.function(*args,**kwargs);self.tt.synchronize_device(self.device);elapsed=(time.perf_counter_ns()-begin)*1e-9
        self.records.setdefault(self.name,[]).append(elapsed);return value


def profile():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=directory();path=folder/'detail-profile.json';a=read_json(folder/'audit.json')
    if path.exists():raise FileExistsError('Preserve synchronized phase attribution')
    assert a['passed'] and closed(a['sources_sha256']);hashes={**a['sources_sha256'],str(folder/'audit.json'):digest(folder/'audit.json'),str(Path(__file__)):digest(__file__)}
    data=fixtures();initial=np.stack([np.r_[v['qpos'].astype('float64'),v['qvel'].astype('float64'),0.] for v in data]);report=dict(state='running',passed=False,sources_sha256=hashes,cpu_speedup_verified=False);device=world=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch_world_articulated_exact import BatchWorld
            assert TRACE_ALLOC_TRACKING
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            inputs=[ttnn.from_torch(torch.from_numpy(np.stack([v[k] for v in data])),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('ctrl','qfrc_applied','xfrc_applied')]
            with np.load(DATA/'decplm/mujoco-adaptive/batch-dynamics-v1/parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            world=BatchWorld(device,utils,initial,parameters)
            with device_only(utils,allow_control_vector=740,allow_control_scalars=True):
                world.prepare(inputs)
                for _ in range(64):world(inputs)
            world.integrator.reset(initial);ttnn.synchronize_device(device);records={};d=world.dynamics
            for name,p in list(d.programs.items()):
                if name!='fwd_actuation':d.programs[name]=Measured('dynamics/'+name,p,ttnn,device,records)
            for name in ('fk','read_velocity','actuation','mass'):setattr(d,name,Measured('dynamics/'+name,getattr(d,name),ttnn,device,records))
            for name in ('collision','implicit','integrator'):setattr(world,name,Measured(name,getattr(world,name),ttnn,device,records))
            nested={};compact=world.solver.compact
            for name in ('constraints','iteration','contacts'):
                setattr(compact,name,Measured('solver/'+name,getattr(compact,name),ttnn,device,nested))
            compact.material.gather=Measured('solver/material_gather',compact.material.gather,ttnn,device,nested)
            compact.material.expand=Measured('solver/force_expand',compact.material.expand,ttnn,device,nested)
            collision=world.collision.function
            collision.broadphase=Measured('collision/broadphase',collision.broadphase,ttnn,device,nested)
            collision.assemble=Measured('collision/assemble',collision.assemble,ttnn,device,nested)
            for name,p in list(collision.providers.items()):collision.providers[name]=Measured('collision/provider/'+name,p,ttnn,device,nested)
            world.solver.solve=Measured('contact_solver',world.solver.solve,ttnn,device,records)
            with device_only(utils,allow_control_vector=740,allow_control_scalars=True):
                begin=time.perf_counter_ns()
                for _ in range(64):world(inputs)
                ttnn.synchronize_device(device);total=(time.perf_counter_ns()-begin)*1e-9
            state=ttnn.to_torch(world.integrator.state).numpy().copy().view('float64');p=folder/'detail-profile-final.npz';np.savez_compressed(p,state=state);hashes[str(p)]=digest(p)
            hashes[str(folder/'cpu-serial-0.npz')]=digest(folder/'cpu-serial-0.npz')
            with np.load(folder/'cpu-serial-0.npz') as z:expected=z['state']
            pos=float(abs(state[:,:57]-expected[:,:57]).max());vel=float(abs(state[:,57:111]-expected[:,57:111]).max());assert pos<1e-4 and vel<1e-3;assert len(records)==14 and all(len(v)==64 for v in records.values())
            phases={k:dict(calls=len(v),seconds=sum(v),mean_batch_step_seconds=sum(v)/len(v),samples=v) for k,v in records.items()};accounted=sum(v['seconds'] for v in phases.values());assert 0<accounted<=total
            report.update(state='checked',passed=True,nested_phases={k:dict(calls=len(v),seconds=sum(v),mean_call_seconds=sum(v)/len(v),samples=v) for k,v in nested.items()},phases=phases,whole_seconds=total,unattributed_seconds=total-accounted,maximum_qpos_error=pos,maximum_qvel_error=vel,steps=64,batch_size=4,trace_allocation_tracking=True,scope='One diagnostic run with synchronization at outer and nested phases; nested times overlap parents and must not be summed with them; host/device combined, not isolated kernel latency or throughput')
            print('BATCH_DETAIL_PROFILE_PASS',sorted([(k,v['seconds']) for k,v in phases.items()],key=lambda x:-x[1]),flush=True)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if world is not None:
                    for p in world.traced_programs:
                        if p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':profile()
