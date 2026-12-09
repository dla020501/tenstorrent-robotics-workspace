"""Fused Newton correctness and measured throughput, distinct from CPU speedup."""
from pathlib import Path
from statistics import median
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    root=Path(root);component=root/'batch-newton-exact-linear-v1';world=root/'batch-world-v1';timing=root/'batch-world-collision-parallel-timing-v1'
    c=read_json(component/'audit.json',{});w=read_json(world/'collision_parallel-proof.json',{});t=read_json(timing/'audit.json',{});n=read_json(timing/'native.json',{});cpu=read_json(timing/'cpu.json',{})
    def valid(a,name):
        p=ROOT/'tt_isaac'/name
        return bool(a.get('passed') and a.get('sources_sha256',{}).get(str(p))==digest(p) and closed(a.get('sources_sha256')))
    micro=read_json(root/'exact-sfpu-reduce-v2/audit.json',{});boundary=read_json(root/'exact-sfpu-reduce-v2/boundary-audit.json',{});failed=read_json(root/'exact-sfpu-reduce-v1/native.json',{})
    kernel_ok=bool(valid(micro,'mujoco_exact_sfpu_reduce_audit_v2.py') and valid(boundary,'mujoco_exact_sfpu_reduce_boundary_audit.py') and len(micro.get('records',[]))==8 and len(boundary.get('records',[]))==24 and all(r.get('bit_exact') is True for a in (micro,boundary) for r in a.get('records',[])))
    graph=read_json(root/'articulated-exact-v1/audit.json',{})
    graph_ok=bool(valid(graph,'mujoco_articulated_exact_audit.py') and graph.get('reductions')==81 and graph.get('records')==[dict(stage=k,reductions=v,reproduced=True) for k,v in [('com_pos',28),('crb',11),('fwd_velocity',42)]])
    packed=read_json(root/'collision-parallel-v3/audit.json',{})
    pack_ok=bool(valid(packed,'mujoco_batch_collision_parallel_audit.py') and packed.get('environments')==21 and packed.get('contact_slots')==12495 and [r.get('batch_size') for r in packed.get('records',[])]==[1,4,16] and all(r.get('bit_exact') is True for r in packed.get('records',[])))
    component_ok=bool(pack_ok and graph_ok and kernel_ok and valid(c,'mujoco_batch_newton_exact_linear_audit.py') and c.get('all_outputs_bit_exact') and c.get('environments')==36 and c.get('distinct_cases')==33 and c.get('full_force_rows')==37521 and c.get('constraint_replays')==9 and c.get('fused_replays')==54)
    trajectory=bool(component_ok and valid(w,'mujoco_batch_world_collision_parallel_audit.py') and w.get('bit_exact_previous_states') and w.get('trace_schedule_verified') and w.get('independent_original_c_verified') and w.get('trace_allocation_tracking') and w.get('steps')==64 and w.get('environments')==256 and w.get('captured_programs')==10 and w.get('trace_replays')==[64]*6+[63,433,7,39] and w.get('maximum_qpos_error',1)<1e-4 and w.get('maximum_qvel_error',1)<1e-3)
    measured=bool(trajectory and valid(t,'mujoco_batch_world_collision_parallel_timing.py') and t.get('matched_accuracy_verified') and t.get('batch_size')==4 and t.get('steps')==64 and t.get('native_trials')==3 and t.get('cpu_trials')==6 and t.get('maximum_qpos_error',1)<1e-4 and t.get('maximum_qvel_error',1)<1e-3)
    if measured:
        try:
            assert [r['trial'] for r in n['records']]==[0,1,2] and [(r['mode'],r['trial']) for r in cpu['records']]==[(m,i) for m in ('serial','parallel4') for i in range(3)]
            elapsed=median(r['seconds'] for r in n['records']);cpus={m:median(r['seconds'] for r in cpu['records'] if r['mode']==m) for m in ('serial','parallel4')};ratio=min(cpus.values())/elapsed
            assert elapsed>0 and all(v>0 for v in cpus.values()) and t['native_median_seconds']==elapsed and t['cpu_median_seconds']==cpus and t['cpu_speedup_ratio']==ratio and t['cpu_speedup_verified']==(ratio>1)
        except (AssertionError,KeyError,TypeError,ValueError,ZeroDivisionError):measured=False
    previous=read_json(root/'batch-world-articulated-exact-timing-v1/audit.json',{});comparison=bool(measured and previous.get('passed') and closed(previous.get('sources_sha256')))
    return dict(packing_verified=pack_ok,packing_environments=21 if pack_ok else 0,failed_packing_attempts=[read_json(root/(f'collision-parallel-v{i}/native.json'),{}).get('error','').split('\n')[0] for i in (1,2)],graph_verified=graph_ok,reductions=81 if graph_ok else 0,kernel_verified=kernel_ok,kernel_cases=32 if kernel_ok else 0,boundary_cases=24 if kernel_ok else 0,first_failed_attempt=failed.get('error'),component_verified=component_ok,component_environments=36 if component_ok else 0,full_force_rows=37521 if component_ok else 0,trajectory_verified=trajectory,steps=64 if trajectory else 0,environments=256 if trajectory else 0,captured_programs=10 if trajectory else 0,bit_exact_previous=trajectory,measurement_verified=measured,state='checked' if measured else n.get('state','pending'),native_environment_steps_per_second=t.get('native_environment_steps_per_second') if measured else None,cpu_environment_steps_per_second=t.get('cpu_environment_steps_per_second') if measured else None,cpu_speedup_ratio=t.get('cpu_speedup_ratio') if measured else None,cpu_speedup_verified=bool(measured and t['cpu_speedup_verified']),previous_npu_seconds=previous.get('native_median_seconds') if comparison else None,native_seconds=t.get('native_median_seconds') if measured else None,npu_time_reduction_fraction=1-t['native_median_seconds']/previous['native_median_seconds'] if comparison else None,live=live(n,'tt_isaac.mujoco_batch_world_collision_parallel_timing'),complete_batched_physics_verified=False,error=n.get('error'),scope='Parallel contact reset/packing with disjoint writes; articulated exact world retained; broader trajectories/task success/CPU acceleration remain separate')
