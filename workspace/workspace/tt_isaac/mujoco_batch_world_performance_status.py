"""Tracked batch execution and matched CPU throughput, without speedup inflation."""
from pathlib import Path
from statistics import median
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    root=Path(root);folder=root/'batch-world-v1';a=read_json(folder/'trace-proof.json',{});p=ROOT/'tt_isaac/mujoco_batch_world_trace_audit.py'
    trace=bool(a.get('passed') and a.get('independent_original_c_verified') and a.get('trace_allocation_tracking') is True and a.get('captured_programs')==11 and a.get('steps')==64 and a.get('environments')==256 and a.get('trace_replays')==[64]*6+[63,433,433,7,39] and a.get('maximum_qpos_error',1)<1e-4 and a.get('maximum_qvel_error',1)<1e-3 and a.get('sources_sha256',{}).get(str(p))==digest(p) and closed(a.get('sources_sha256')))
    timing=root/'batch-world-timing-v1';t=read_json(timing/'audit.json',{});n=read_json(timing/'native.json',{});c=read_json(timing/'cpu.json',{});p=ROOT/'tt_isaac/mujoco_batch_world_timing.py'
    verified=bool(trace and t.get('passed') and t.get('matched_accuracy_verified') and t.get('batch_size')==4 and t.get('steps')==64 and t.get('native_trials')==3 and t.get('cpu_trials')==6 and t.get('maximum_qpos_error',1)<1e-4 and t.get('maximum_qvel_error',1)<1e-3 and t.get('sources_sha256',{}).get(str(p))==digest(p) and closed(t.get('sources_sha256')))
    if verified:
        try:
            assert [r['trial'] for r in n['records']]==[0,1,2]
            assert [(r['mode'],r['trial']) for r in c['records']]==[(m,i) for m in ('serial','parallel4') for i in range(3)]
            elapsed=median(r['seconds'] for r in n['records']);cpu={m:median(r['seconds'] for r in c['records'] if r['mode']==m) for m in ('serial','parallel4')};ratio=min(cpu.values())/elapsed
            assert elapsed>0 and all(v>0 for v in cpu.values()) and t['native_median_seconds']==elapsed and t['cpu_median_seconds']==cpu and t['cpu_speedup_ratio']==ratio and t['cpu_speedup_verified']==(ratio>1)
        except (AssertionError,KeyError,TypeError,ValueError,ZeroDivisionError):verified=False
    pr=read_json(timing/'profile.json',{});pp=ROOT/'tt_isaac/mujoco_batch_world_profile.py'
    profile=bool(pr.get('passed') and pr.get('steps')==64 and pr.get('batch_size')==4 and pr.get('trace_allocation_tracking') and pr.get('maximum_qpos_error',1)<1e-4 and pr.get('maximum_qvel_error',1)<1e-3 and len(pr.get('phases',{}))==14 and all(v.get('calls')==64 and len(v.get('samples',[]))==64 and v.get('seconds',0)>0 for v in pr.get('phases',{}).values()) and pr.get('sources_sha256',{}).get(str(pp))==digest(pp) and closed(pr.get('sources_sha256')))
    hot=sorted([dict(name=k,mean_batch_step_seconds=v['mean_batch_step_seconds']) for k,v in pr.get('phases',{}).items()],key=lambda v:-v['mean_batch_step_seconds'])[:3] if profile else []
    failure=read_json(folder/'trace.json',{})
    return dict(profile_verified=profile,dominant_phases=hot,trace_verified=trace,captured_programs=11 if trace else 0,trace_steps=64 if trace else 0,measurement_verified=verified,state='checked' if verified else n.get('state','pending'),native_environment_steps_per_second=t.get('native_environment_steps_per_second') if verified else None,cpu_environment_steps_per_second=t.get('cpu_environment_steps_per_second') if verified else None,cpu_speedup_ratio=t.get('cpu_speedup_ratio') if verified else None,cpu_speedup_verified=bool(verified and t['cpu_speedup_verified']),native_trials=3 if verified else 0,cpu_trials=6 if verified else 0,previous_trace_failure=failure.get('error') if failure.get('state')=='failed' else None,live=live(n,'tt_isaac.mujoco_batch_world_timing'),error=n.get('error'),complete_batched_physics_verified=False,scope='Warm 4-environment throughput; host dispatch/control and device execution included; initialization/reset/output I/O excluded; original task and broader coverage remain unverified')
