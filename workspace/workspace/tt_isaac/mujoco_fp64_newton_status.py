"""FP64 Newton component and integrated-control evidence, without speed claims."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def status(root):
 root=Path(root);component=read_json(root/'newton-fp64-iteration-v1/audit.json',{});control=read_json(root/'batch16-control-v3/audit.json',{});fallback=read_json(root/'batch16-fp64-fallback-v1/audit.json',{})
 def authentic(value,producer):
  p=ROOT/'tt_isaac'/producer
  return bool(value.get('sources_sha256',{}).get(str(p))==digest(p) and closed(value.get('sources_sha256')))
 comp=bool(component.get('passed') and authentic(component,'mujoco_newton_fp64_iteration_audit.py') and component.get('environments')==80 and component.get('search_environments')==160 and component.get('search_replays')==20 and component.get('iteration_replays')==38 and component.get('sticky_lanes')==84 and component.get('iterations_exact') and component.get('physics_cpu_fallback') is False)
 valid_control=bool(control and authentic(control,'mujoco_batch16_control_audit_v3.py'))
 events=bool(comp and valid_control and control.get('passed') and control.get('steps')==64 and control.get('environments')==1024 and control.get('distinct_initial_states')==16 and control.get('reset_events')==24 and control.get('reset_lanes')==16 and control.get('control_change_start')==16 and control.get('control_amplitude')==.002 and control.get('trace_replays',[])[:7]==[64]*7 and control.get('unreset_state_bit_exact') and control.get('reset_targets_bit_exact') and control.get('independent_original_c_verified') and control.get('trace_allocation_tracking') and control.get('maximum_qpos_error',1)<1e-4 and control.get('maximum_qvel_error',1)<1e-3)
 failed=bool(valid_control and control.get('state')=='failed')
 mixed=bool(comp and fallback.get('passed') and authentic(fallback,'mujoco_batch16_fp64_fallback_audit.py') and fallback.get('scenarios')==22 and fallback.get('environments')==352 and fallback.get('individual_fallback_lanes')==16 and fallback.get('overflow_contacts')==[65,80] and fallback.get('unaffected_lanes_bit_exact') and fallback.get('recovery_bit_exact') and fallback.get('physics_cpu_fallback') is False)
 return dict(component_verified=comp,component_environments=80 if comp else 0,iteration_replays=38 if comp else 0,sticky_lanes=84 if comp else 0,control_verified=events,control_accuracy_failed=failed,failed_environment_steps=sum(e.get('passed') is False for row in control.get('records',[]) for e in row.get('errors',[])) if failed else 0,maximum_qpos_error=control.get('maximum_qpos_error') if events or failed else None,maximum_qvel_error=control.get('maximum_qvel_error') if events or failed else None,control_environments=1024 if events else 0,reset_events=24 if events else 0,mixed_fallback_verified=mixed,measurement_verified=False,cpu_speedup_verified=False,scope='Software FP64 on device RISC cores. Compact Newton and bounded control/reset workload; full fallback retains the previous solver. Matched throughput and policy task success remain unverified.')
