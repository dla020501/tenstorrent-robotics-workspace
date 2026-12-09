"""Matched controlled/reset workload timing, including events and host dispatch."""
import os,sys,time,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def folder():return DATA/'decplm/mujoco-adaptive/batch16-triangular-feedback-timing-v1'
def inputs():
 with np.load(DATA/'decplm/mujoco-adaptive/batch16-control-v1/schedule.npz') as z:return {k:z[k].copy() for k in z.files}
def sources():
 p=DATA/'decplm/mujoco-adaptive/batch16-triangular-feedback-v1/audit.json';a=read_json(p)
 assert a['passed'] and closed(a['sources_sha256'])
 return {**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
def fresh(name):
 f=folder();f.mkdir(exist_ok=True);p=f/name
 if p.exists():raise FileExistsError(p)
 return p

def cpu():
 import mujoco
 assert mujoco.__version__=='3.3.2'
 path=fresh('cpu.json');hashes=sources();s=inputs();m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));records=[]
 def make():
  states=[mujoco.MjData(m) for _ in range(16)]
  for d,initial in zip(states,s['initial']):d.qpos[:]=initial[:57];d.qvel[:]=initial[57:111];d.time=initial[111]
  return states
 def lane_step(args):
  lane,d,step=args
  if s['reset_masks'][step,lane]:
   mujoco.mj_resetData(m,d);v=s['reset_states'][step,lane];d.qpos[:]=v[:57];d.qvel[:]=v[57:111];d.time=v[111]
  d.ctrl[:]=s['controls'][step,lane];d.qfrc_applied[:]=s['qfrc_applied'][lane];d.xfrc_applied[:]=s['xfrc_applied'][lane];mujoco.mj_step(m,d)
 with ThreadPoolExecutor(max_workers=4) as p4,ThreadPoolExecutor(max_workers=16) as p16:
  for mode,pool in (('serial',None),('parallel4',p4),('parallel16',p16)):
   for trial in (-1,0,1,2):
    states=make();samples=[];trajectory=[]
    for step in range(64):
     begin=time.perf_counter_ns();args=[(lane,d,step) for lane,d in enumerate(states)]
     if pool is None:
      for arg in args:lane_step(arg)
     else:list(pool.map(lane_step,args))
     samples.append((time.perf_counter_ns()-begin)*1e-9)
     trajectory.append(np.stack([np.r_[d.qpos,d.qvel,d.time] for d in states]))
    if trial<0:continue
    trajectory=np.stack(trajectory)
    with np.load(DATA/'decplm/mujoco-adaptive/batch16-control-v1/cpu.npz') as z:np.testing.assert_array_equal(trajectory,z['state'])
    file=f'cpu-{mode}-{trial}.npz';np.savez_compressed(folder()/file,state=trajectory);records.append(dict(mode=mode,trial=trial,seconds=sum(samples),samples=samples,file=file,sha256=digest(folder()/file)))
 write_json(path,dict(passed=True,sources_sha256=hashes,records=records,batch_size=16,steps=64,warmup_steps=64,events_timed=True,output_io_timed=False,cpu_affinity=sorted(os.sched_getaffinity(0)),checked_at=now()));print('CONTROL_CPU_TIMING',[(r['mode'],r['seconds']) for r in records],flush=True)

def native():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';path=fresh('native.json');hashes=sources();s=inputs();report=dict(passed=False,state='running',sources_sha256=hashes,records=[],batch_size=16,steps=64,warmup_steps=64,events_timed=True,output_io_timed=False,physics_cpu_fallback=False,cpu_speedup_verified=False);device=world=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_batch16_world_triangular_feedback_v1 import BatchWorld
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   values=[upload(s['controls'][0]),upload(s['qfrc_applied']),upload(s['xfrc_applied'])]
   with np.load(DATA/'decplm/mujoco-adaptive/batch-dynamics-v1/parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
   world=BatchWorld(device,utils,s['initial'],parameters)
   with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world.prepare(values)
   for trial in (-1,0,1,2):
    world.integrator.reset(s['initial']);tt.synchronize_device(device);before=[p.replays for p in world.traced_programs];samples=[];trajectory=[]
    for step in range(64):
     tt.synchronize_device(device);begin=time.perf_counter_ns()
     with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):
      mask=s['reset_masks'][step]
      if mask.any():world.integrator.reset(s['reset_states'][step],mask.tolist())
      temporary=upload(s['controls'][step]);tt.copy(temporary,values[0]);del temporary
      world(values);tt.synchronize_device(device)
     samples.append((time.perf_counter_ns()-begin)*1e-9)
     state=tt.to_torch(world.integrator.state).numpy().copy().view('float64');trajectory.append(state)
     with np.load(DATA/'decplm/mujoco-adaptive/batch16-triangular-feedback-v1'/f'step-{step}.npz') as z:np.testing.assert_array_equal(state,z['state'])
    if trial<0:print('CONTROL_TIMING_WARMED',flush=True);continue
    file=f'native-{trial}.npz';np.savez_compressed(folder()/file,state=np.stack(trajectory));report['records'].append(dict(trial=trial,seconds=sum(samples),samples=samples,file=file,sha256=digest(folder()/file),trace_replays=[p.replays-b for p,b in zip(world.traced_programs,before)]));write_json(path,report);print('CONTROL_TIMING_TRIAL',trial,sum(samples),flush=True)
   report.update(passed=True,state='checked',trace_allocation_tracking=True,all_steps_bit_exact_to_audited_native=True)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if world is not None:
     for p in world.traced_programs:
      if p.trace is not None:tt.release_trace(device,p.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})

def audit():
 path=fresh('audit.json');n=read_json(folder()/'native.json');c=read_json(folder()/'cpu.json');hashes=sources()
 assert n['passed'] and c['passed'] and closed(n['sources_sha256']) and closed(c['sources_sha256']) and n['all_steps_bit_exact_to_audited_native'] and n['trace_allocation_tracking'] and not n['physics_cpu_fallback']
 assert [r['trial'] for r in n['records']]==[0,1,2]
 assert [(r['mode'],r['trial']) for r in c['records']]==[(m,i) for m in ('serial','parallel4','parallel16') for i in range(3)]
 expected=None;maxpos=maxvel=0.
 for name,report in (('cpu',c),('native',n)):
  hashes.update(report['sources_sha256']);hashes[str(folder()/(name+'.json'))]=digest(folder()/(name+'.json'))
  assert report['steps']==64 and report['batch_size']==16 and report['warmup_steps']==64 and report['events_timed'] and not report['output_io_timed']
  for row in report['records']:
   p=folder()/row['file'];assert digest(p)==row['sha256'] and len(row['samples'])==64 and min(row['samples'])>0 and row['seconds']==sum(row['samples']);hashes[str(p)]=digest(p)
   with np.load(p) as z:state=z['state'].copy()
   assert state.shape==(64,16,112) and np.isfinite(state).all()
   if name=='cpu':
    if expected is None:expected=state
    else:np.testing.assert_array_equal(state,expected)
   else:
    pos=float(abs(state[:,:,:57]-expected[:,:,:57]).max());vel=float(abs(state[:,:,57:111]-expected[:,:,57:111]).max());assert pos<1e-4 and vel<1e-3;np.testing.assert_array_equal(state[:,:,111],expected[:,:,111]);maxpos=max(maxpos,pos);maxvel=max(maxvel,vel)
 native_seconds=float(np.median([r['seconds'] for r in n['records']]));cpu_seconds={m:float(np.median([r['seconds'] for r in c['records'] if r['mode']==m])) for m in ('serial','parallel4','parallel16')};ratio=min(cpu_seconds.values())/native_seconds
 write_json(path,dict(passed=True,sources_sha256=hashes,native_median_seconds=native_seconds,cpu_median_seconds=cpu_seconds,native_environment_steps_per_second=1024/native_seconds,cpu_environment_steps_per_second={m:1024/t for m,t in cpu_seconds.items()},cpu_speedup_ratio=ratio,cpu_speedup_verified=ratio>1,matched_accuracy_verified=True,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,steps=64,batch_size=16,native_trials=3,cpu_trials=9,scope='Controlled/reset64x16 workload; per-step timings include host events, control upload, dispatch and device synchronization. Initialization and diagnostic state export/file I/O excluded on both paths.',checked_at=now()));print('CONTROL_TIMING_AUDIT',native_seconds,cpu_seconds,ratio,flush=True)
if __name__=='__main__':globals()[sys.argv[1]]()
