"""Execute the validated batch engine; independently audit original C afterward."""
import os,sys,fcntl,time,subprocess
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_simulator_jobs import job_dir

def main():
 data=Path(sys.argv[1]);identifier=sys.argv[2];folder=job_dir(data,identifier);request=read_json(folder/'request.json');steps=request['steps'];assert type(steps) is int and 1<=steps<=64
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive'
 report=dict(state='initializing',passed=False,steps=steps,batch_size=16,completed_steps=0,engine='fp64-cached-v11',workload='original-model-control-reset-v1',physics_cpu_fallback=False,started_at=now());device=world=None
 def save():write_json(folder/'status.json',report)
 save()
 try:
  proof_path=root/'batch16-control-v11/audit.json';proof=read_json(proof_path);assert proof['passed'] and proof['independent_original_c_verified'] and closed(proof['sources_sha256'])
  sources={**proof['sources_sha256'],str(proof_path):digest(proof_path),str(Path(__file__)):digest(__file__),str(folder/'request.json'):digest(folder/'request.json')}
  for evidence in ('batch16-control-timing-v8/audit.json','batch16-cached-fallback-v1/audit.json'):
   p=root/evidence;a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
  with np.load(root/'batch16-control-v1/schedule.npz') as z:s={k:z[k].copy() for k in z.files}
  with device_lock_path().open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   try:
    import torch,ttnn as tt
    from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
    from .generated_runtime import device_only
    from .mujoco_batch16_world_cached_search import BatchWorld
    assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
    device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
    def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
    inputs=[upload(s['controls'][0]),upload(s['qfrc_applied']),upload(s['xfrc_applied'])]
    with np.load(root/'batch-dynamics-v1/parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
    world=BatchWorld(device,utils,s['initial'],parameters)
    with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world.prepare(inputs)
    states=[];samples=[];report.update(state='running',trace_allocation_tracking=True);save()
    for step in range(steps):
     tt.synchronize_device(device);begin=time.perf_counter_ns()
     with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):
      mask=s['reset_masks'][step]
      if mask.any():world.integrator.reset(s['reset_states'][step],mask.tolist())
      temporary=upload(s['controls'][step]);tt.copy(temporary,inputs[0]);del temporary;world(inputs);tt.synchronize_device(device)
     samples.append((time.perf_counter_ns()-begin)*1e-9);state=tt.to_torch(world.integrator.state).numpy().copy().view('float64');assert np.isfinite(state).all();states.append(state)
     report.update(completed_steps=step+1,simulation_seconds=sum(samples));save()
    output=folder/'trajectory.npz';np.savez_compressed(output,state=np.stack(states),step_seconds=np.array(samples));sources[str(output)]=digest(output)
    report.update(state='auditing',sources_sha256=sources,simulation_seconds=sum(samples),environment_steps_per_second=steps*16/sum(samples),timing_scope='One run including control upload, selective resets, dispatch and synchronized device execution; initialization/output I/O excluded. Not a repeated matched benchmark.',cpu_speedup_verified=False);save()
   finally:
    if device is not None:
     if world is not None:
      for p in world.traced_programs:
       if p.trace is not None:tt.release_trace(device,p.trace)
     tt.close_mesh_device(device)
  # This CPU comparison runs only after all NPU physics is finished and closed.
  env={**os.environ,'JAX_PLATFORMS':'cpu'}
  subprocess.run([str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.mujoco_simulator_audit',str(data),identifier],cwd=ROOT,env=env,check=True)
  audit=read_json(folder/'audit.json');assert audit['passed'];report.update(state='completed',passed=True,independent_original_c_verified=True,audit_sha256=digest(folder/'audit.json'),accuracy=audit['accuracy'],finished_at=now());save()
 except BaseException as error:
  report.update(state='cancelled' if isinstance(error,KeyboardInterrupt) else 'failed',passed=False,error=f'{type(error).__name__}: {error}',finished_at=now());save();raise
if __name__=='__main__':main()
