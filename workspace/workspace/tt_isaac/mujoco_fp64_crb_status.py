"""Current FP64 mass/Newton accuracy evidence, separate from unmeasured speed."""
from pathlib import Path
from statistics import median
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def evaluate(root,control_version,timing_version,timing_producer,handoff_key='all_steps_bit_exact_to_v4'):
 root=Path(root);a=read_json(root/f'batch16-control-{control_version}/audit.json',{});n=read_json(root/f'batch16-control-{control_version}/native.json',{});c=read_json(root/'crb-fp64-v1/native-v3.json',{})
 def authentic(value,name):
  p=ROOT/'tt_isaac'/name
  return bool(value.get('sources_sha256',{}).get(str(p))==digest(p) and closed(value.get('sources_sha256')))
 component=bool(c.get('passed') and c.get('environments')==96 and c.get('replays')==6 and c.get('physics_cpu_fallback') is False and c.get('trace_allocation_tracking') and authentic(c,'mujoco_crb_fp64_native_v3.py'))
 valid=bool(a and authentic(a,f'mujoco_batch16_control_audit_{control_version}.py'))
 records=a.get('records',[])
 covered=bool(len(records)==64 and [r.get('step') for r in records]==list(range(64)) and all(r.get('passed') and len(r.get('errors',[]))==16 and [e.get('lane') for e in r['errors']]==list(range(16)) and all(e.get('passed') and 0<=e.get('qpos',1)<1e-4 and 0<=e.get('qvel',1)<1e-3 for e in r['errors']) for r in records))
 verified=bool(component and valid and a.get('passed') and covered and a.get('steps')==64 and a.get('environments')==1024 and a.get('distinct_initial_states')==16 and a.get('reset_events')==24 and a.get('reset_lanes')==16 and a.get('control_change_start')==16 and a.get('control_amplitude')==.002 and a.get('independent_original_c_verified') and a.get('unreset_state_bit_exact') and a.get('reset_targets_bit_exact') and a.get('trace_allocation_tracking') and a.get('maximum_qpos_error',1)<1e-4 and a.get('maximum_qvel_error',1)<1e-3 and n.get('passed') and n.get('physics_cpu_fallback') is False and authentic(n,f'mujoco_batch16_control_native_{control_version}.py'))
 t=read_json(root/f'batch16-control-timing-{timing_version}/audit.json',{});tn=read_json(root/f'batch16-control-timing-{timing_version}/native.json',{});tc=read_json(root/f'batch16-control-timing-{timing_version}/cpu.json',{})
 measured=False
 if verified and t.get('passed') and t.get('matched_accuracy_verified') and authentic(t,timing_producer):
  try:
   assert t['batch_size']==16 and t['steps']==64 and t['native_trials']==3 and t['cpu_trials']==9 and t['maximum_qpos_error']<1e-4 and t['maximum_qvel_error']<1e-3
   assert tn['passed'] and tc['passed'] and tn['trace_allocation_tracking'] and tn[handoff_key] and tn['physics_cpu_fallback'] is False
   for value in (tn,tc):assert value['events_timed'] and not value['output_io_timed'] and authentic(value,timing_producer)
   assert [r['trial'] for r in tn['records']]==[0,1,2]
   assert [(r['mode'],r['trial']) for r in tc['records']]==[(m,i) for m in ('serial','parallel4','parallel16') for i in range(3)]
   native=median(r['seconds'] for r in tn['records']);cpu={m:median(r['seconds'] for r in tc['records'] if r['mode']==m) for m in ('serial','parallel4','parallel16')}
   assert native>0 and min(cpu.values())>0 and t['native_median_seconds']==native and t['cpu_median_seconds']==cpu
   ratio=min(cpu.values())/native
   assert t['cpu_speedup_ratio']==ratio and t['cpu_speedup_verified']==(ratio>1) and t['native_environment_steps_per_second']==1024/native and t['cpu_environment_steps_per_second']=={m:1024/v for m,v in cpu.items()}
   measured=True
  except (AssertionError,KeyError,ValueError,TypeError,ZeroDivisionError):pass
 return dict(component_verified=component,control_verified=verified,control_environments=1024 if verified else 0,reset_events=24 if verified else 0,maximum_qpos_error=a.get('maximum_qpos_error') if valid else None,maximum_qvel_error=a.get('maximum_qvel_error') if valid else None,measurement_verified=measured,cpu_speedup_verified=bool(measured and t['cpu_speedup_verified']),native_environment_steps_per_second=t.get('native_environment_steps_per_second') if measured else None,cpu_environment_steps_per_second=t.get('cpu_environment_steps_per_second') if measured else None,cpu_speedup_ratio=t.get('cpu_speedup_ratio') if measured else None,accuracy_report=f'/api/decplm/mujoco-mesh/reference/batch16-control-{control_version}/audit.json',scope='FP64 CRB and compact Newton on device RISC cores; original C controlled/reset64x16 trajectory. Controlled/reset matched throughput is a separate evidence gate; policy task success unverified.')


def status(root):
 return evaluate(root,'v4','v1','mujoco_batch16_control_timing.py')
