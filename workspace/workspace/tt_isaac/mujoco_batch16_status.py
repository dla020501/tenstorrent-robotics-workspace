"""Separate batch16 component, mixed routing, trajectory and throughput evidence."""
from pathlib import Path
from statistics import median
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(root):
    root=Path(root)
    def load(name,file='audit.json'):return read_json(root/name/file,{})
    c=load('batch16-solver-opt-v1');f=load('batch16-fallback-v1');w=load('batch16-world-v1','proof.json');t=load('batch16-world-timing-v1')
    def valid(a,name):
        p=ROOT/'tt_isaac'/name
        return bool(a.get('passed') is True and a.get('sources_sha256',{}).get(str(p))==digest(p) and closed(a.get('sources_sha256')))
    component=bool(valid(c,'mujoco_batch16_solver_audit.py') and c.get('batch_size')==16 and c.get('environments')==48 and c.get('distinct_cases')==33 and c.get('all_outputs_bit_exact') and len(c.get('fields',[]))==15 and c.get('full_force_rows')==37521 and c.get('constraint_replays')==3 and c.get('fused_replays')==24)
    mixed=bool(component and valid(f,'mujoco_batch16_fallback_audit.py') and f.get('batch_size')==16 and f.get('scenarios')==22 and f.get('environments')==352 and f.get('individual_fallback_lanes')==16 and f.get('overflow_contacts')==[65,80] and f.get('unaffected_lanes_bit_exact') and f.get('recovery_bit_exact') and f.get('full_constraint_replays')==42 and f.get('compact_constraint_replays')==21 and f.get('trace_allocation_tracking') and f.get('physics_cpu_fallback') is False)
    trajectory=bool(mixed and valid(w,'mujoco_batch16_world_audit.py') and w.get('batch_size')==16 and w.get('steps')==64 and w.get('environments')==1024 and w.get('distinct_initial_states')==4 and w.get('bit_exact_batch4') and w.get('independent_original_c_verified') and w.get('trace_allocation_tracking') and w.get('maximum_qpos_error',1)<1e-4 and w.get('maximum_qvel_error',1)<1e-3 and w.get('trace_replays')==[64]*6+[63,433,28,156])
    measured=bool(trajectory and valid(t,'mujoco_batch16_world_timing.py') and t.get('matched_accuracy_verified') and t.get('batch_size')==16 and t.get('steps')==64 and t.get('native_trials')==3 and t.get('cpu_trials')==9 and t.get('maximum_qpos_error',1)<1e-4 and t.get('maximum_qvel_error',1)<1e-3)
    if measured:
        try:
            n=load('batch16-world-timing-v1','native.json');cpu=load('batch16-world-timing-v1','cpu.json');modes=('serial','parallel4','parallel16')
            assert [r['trial'] for r in n['records']]==[0,1,2] and [(r['mode'],r['trial']) for r in cpu['records']]==[(m,i) for m in modes for i in range(3)]
            elapsed=median(r['seconds'] for r in n['records']);cpus={m:median(r['seconds'] for r in cpu['records'] if r['mode']==m) for m in modes};ratio=min(cpus.values())/elapsed
            assert elapsed>0 and all(v>0 for v in cpus.values()) and t['native_median_seconds']==elapsed and t['cpu_median_seconds']==cpus and t['cpu_speedup_ratio']==ratio and t['cpu_speedup_verified']==(ratio>1) and t['native_environment_steps_per_second']==1024/elapsed and t['cpu_environment_steps_per_second']=={m:1024/v for m,v in cpus.items()}
        except (KeyError,ValueError,TypeError,AssertionError,ZeroDivisionError):measured=False
    return dict(batch_size=16,component_verified=component,component_environments=48 if component else 0,component_fields=15 if component else 0,mixed_routing_verified=mixed,mixed_scenarios=22 if mixed else 0,mixed_environments=352 if mixed else 0,individual_fallback_lanes=16 if mixed else 0,overflow_contacts=[65,80] if mixed else [],trajectory_verified=trajectory,steps=64 if trajectory else 0,environments=1024 if trajectory else 0,distinct_initial_states=4 if trajectory else 0,bit_exact_batch4=trajectory,measurement_verified=measured,native_environment_steps_per_second=t.get('native_environment_steps_per_second') if measured else None,cpu_environment_steps_per_second=t.get('cpu_environment_steps_per_second') if measured else None,cpu_speedup_verified=bool(measured and t['cpu_speedup_verified']),complete_batched_physics_verified=False,scope='Batch16 staged evidence; initial trajectory repeats four states. Wider state/control/reset coverage and policy task success remain pending.')
