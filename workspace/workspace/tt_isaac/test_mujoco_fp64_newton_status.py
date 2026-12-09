from copy import deepcopy
import pytest
from . import mujoco_fp64_newton_status as target

@pytest.fixture
def evidence(monkeypatch):
 def proof(name,**values):return dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac'/name):'hash'},**values)
 reports={
 'newton-fp64-iteration-v1':proof('mujoco_newton_fp64_iteration_audit.py',environments=80,search_environments=160,search_replays=20,iteration_replays=38,sticky_lanes=84,iterations_exact=True,physics_cpu_fallback=False),
 'batch16-control-v3':proof('mujoco_batch16_control_audit_v3.py',steps=64,environments=1024,distinct_initial_states=16,reset_events=24,reset_lanes=16,control_change_start=16,control_amplitude=.002,trace_replays=[64]*7+[500,0,0],unreset_state_bit_exact=True,reset_targets_bit_exact=True,independent_original_c_verified=True,trace_allocation_tracking=True,maximum_qpos_error=1e-5,maximum_qvel_error=.0008),
 'batch16-fp64-fallback-v1':proof('mujoco_batch16_fp64_fallback_audit.py',scenarios=22,environments=352,individual_fallback_lanes=16,overflow_contacts=[65,80],unaffected_lanes_bit_exact=True,recovery_bit_exact=True,physics_cpu_fallback=False)}
 monkeypatch.setattr(target,'read_json',lambda p,default:deepcopy(reports.get(p.parent.name,{})));monkeypatch.setattr(target,'digest',lambda p:'hash');monkeypatch.setattr(target,'closed',lambda s:True)
 return reports

def test_accuracy_does_not_claim_speed(evidence):
 s=target.status('/unused');assert s['component_verified'] and s['control_verified'] and s['mixed_fallback_verified'];assert not s['measurement_verified'] and not s['cpu_speedup_verified']

@pytest.mark.parametrize('folder,key,value',[
 ('newton-fp64-iteration-v1','physics_cpu_fallback',True),('newton-fp64-iteration-v1','iterations_exact',False),('newton-fp64-iteration-v1','sticky_lanes',0),
 ('batch16-control-v3','reset_events',23),('batch16-control-v3','trace_replays',[]),('batch16-control-v3','maximum_qvel_error',.001),('batch16-control-v3','distinct_initial_states',4),('batch16-control-v3','independent_original_c_verified',False)])
def test_incomplete_proof_rejected(evidence,folder,key,value):
 evidence[folder][key]=value;assert not target.status('/unused')['control_verified']

def test_fallback_is_separate(evidence):
 evidence['batch16-fp64-fallback-v1']['recovery_bit_exact']=False;s=target.status('/unused');assert s['control_verified'] and not s['mixed_fallback_verified']

def test_failure_remains_visible(evidence):
 evidence['batch16-control-v3'].update(passed=False,state='failed',maximum_qvel_error=.002,records=[dict(errors=[dict(passed=False)])]);s=target.status('/unused');assert s['component_verified'] and s['control_accuracy_failed'] and s['failed_environment_steps']==1 and not s['control_verified']

def test_hash_change_rejects_all(evidence,monkeypatch):
 monkeypatch.setattr(target,'closed',lambda s:False);s=target.status('/unused');assert not s['component_verified'] and not s['control_verified'] and not s['mixed_fallback_verified']
