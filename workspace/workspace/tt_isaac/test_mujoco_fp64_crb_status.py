from copy import deepcopy
import pytest
from . import mujoco_fp64_crb_status as target

@pytest.fixture
def evidence(monkeypatch):
 def proof(name,**kw):return dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac'/name):'hash'},**kw)
 a=proof('mujoco_batch16_control_audit_v4.py',steps=64,environments=1024,distinct_initial_states=16,reset_events=24,reset_lanes=16,control_change_start=16,control_amplitude=.002,independent_original_c_verified=True,unreset_state_bit_exact=True,reset_targets_bit_exact=True,trace_allocation_tracking=True,maximum_qpos_error=1e-5,maximum_qvel_error=.0008,records=[dict(step=i,passed=True,errors=[dict(lane=j,passed=True,qpos=1e-5,qvel=.0008) for j in range(16)]) for i in range(64)])
 reports={('batch16-control-v4','audit.json'):a,('batch16-control-v4','native.json'):proof('mujoco_batch16_control_native_v4.py',physics_cpu_fallback=False),('crb-fp64-v1','native-v3.json'):proof('mujoco_crb_fp64_native_v3.py',environments=96,replays=6,physics_cpu_fallback=False,trace_allocation_tracking=True)}
 monkeypatch.setattr(target,'read_json',lambda p,default:deepcopy(reports.get((p.parent.name,p.name),{})));monkeypatch.setattr(target,'digest',lambda p:'hash');monkeypatch.setattr(target,'closed',lambda s:True)
 return reports

def test_accuracy_is_not_speed(evidence):
 s=target.status('/unused');assert s['component_verified'] and s['control_verified'] and s['control_environments']==1024;assert not s['measurement_verified'] and not s['cpu_speedup_verified']

@pytest.mark.parametrize('fault',['missing_step','missing_lane','duplicate_lane','large_error','nan_error','cpu_fallback','stale_source','no_reset','unverified_component'])
def test_rejects_false_pass(evidence,fault):
 a=evidence[('batch16-control-v4','audit.json')]
 if fault=='missing_step':a['records'].pop()
 elif fault=='missing_lane':a['records'][0]['errors'].pop()
 elif fault=='duplicate_lane':a['records'][0]['errors'][1]['lane']=0
 elif fault=='large_error':a['records'][63]['errors'][15]['qvel']=.001
 elif fault=='nan_error':a['records'][0]['errors'][0]['qpos']=float('nan')
 elif fault=='cpu_fallback':evidence[('batch16-control-v4','native.json')]['physics_cpu_fallback']=True
 elif fault=='stale_source':a['sources_sha256']={}
 elif fault=='no_reset':a['reset_events']=0
 elif fault=='unverified_component':evidence[('crb-fp64-v1','native-v3.json')]['passed']=False
 assert not target.status('/unused')['control_verified']

def test_closed_hashes_required(evidence,monkeypatch):
 monkeypatch.setattr(target,'closed',lambda s:False);assert not target.status('/unused')['control_verified']

@pytest.fixture
def timing(evidence):
 def report(**kw):return dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac/mujoco_batch16_control_timing.py'):'hash'},**kw)
 native=report(events_timed=True,output_io_timed=False,trace_allocation_tracking=True,all_steps_bit_exact_to_v4=True,physics_cpu_fallback=False,records=[dict(trial=i,seconds=128.) for i in range(3)])
 cpu=report(events_timed=True,output_io_timed=False,records=[dict(mode=m,trial=i,seconds=1.) for m in ('serial','parallel4','parallel16') for i in range(3)])
 audit=report(matched_accuracy_verified=True,batch_size=16,steps=64,native_trials=3,cpu_trials=9,maximum_qpos_error=1e-5,maximum_qvel_error=.0008,native_median_seconds=128.,cpu_median_seconds={m:1. for m in ('serial','parallel4','parallel16')},cpu_speedup_ratio=1/128,cpu_speedup_verified=False,native_environment_steps_per_second=8.,cpu_environment_steps_per_second={m:1024. for m in ('serial','parallel4','parallel16')})
 for name,value in (('audit.json',audit),('native.json',native),('cpu.json',cpu)):evidence[('batch16-control-timing-v1',name)]=value
 return audit,native,cpu

def test_slower_measurement_is_visible(timing,evidence):
 s=target.status('/unused');assert s['control_verified'] and s['measurement_verified'] and not s['cpu_speedup_verified'];assert s['native_environment_steps_per_second']==8.

@pytest.mark.parametrize('fault',['false_speedup','wrong_ratio','missing_trial','excluded_events','mismatched_throughput','missing_accuracy'])
def test_inconsistent_timing_rejected(timing,evidence,fault):
 a,n,c=timing
 if fault=='false_speedup':a['cpu_speedup_verified']=True
 elif fault=='wrong_ratio':a['cpu_speedup_ratio']=2.
 elif fault=='missing_trial':c['records'].pop()
 elif fault=='excluded_events':n['events_timed']=False
 elif fault=='mismatched_throughput':a['native_environment_steps_per_second']=1024.
 elif fault=='missing_accuracy':n['all_steps_bit_exact_to_v4']=False
 s=target.status('/unused');assert s['control_verified'] and not s['measurement_verified'] and not s['cpu_speedup_verified']
