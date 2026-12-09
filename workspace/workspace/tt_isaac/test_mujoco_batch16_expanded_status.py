from copy import deepcopy
import pytest
from . import mujoco_batch16_expanded_status as target

@pytest.fixture
def evidence(monkeypatch):
    def proof(name,**values):return dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac'/name):'hash'},**values)
    reports={
      'private-actuation-v1':proof('mujoco_private_actuation_audit.py',environments=1280,batch_sizes=[4,16],trace_replays=[64,64],unit_gear_hinge_actuators=36,bit_exact_c_float32=True,private_state_unchanged=True,trace_allocation_tracking=True),
      'batch16-distinct-v5':proof('mujoco_batch16_distinct_audit.py',steps=64,environments=1024,distinct_initial_states=16,independent_original_c_verified=True,providers=56,added_groups=['g44','g47','g49','g50','g58'],provider_pair_cases=192324,trace_replays=[64]*6+[63,571,28,169],maximum_qpos_error=2e-5,maximum_qvel_error=.0009),
      'batch16-control-extra-v1':proof('mujoco_batch16_control_extra_audit.py',groups=['g93'],batch_sizes=[4,16],environments=2068,pair_cases=37224,independent_original_c_verified=True),
      'batch16-control-v2':proof('mujoco_batch16_control_audit_v2.py',steps=64,environments=1024,distinct_initial_states=16,reset_events=24,reset_lanes=16,control_change_start=16,control_amplitude=.002,unreset_state_bit_exact=True,reset_targets_bit_exact=True,independent_original_c_verified=True,trace_allocation_tracking=True,trace_replays=[64]*7+[500,0,0],maximum_qpos_error=1e-5,maximum_qvel_error=.0008)}
    monkeypatch.setattr(target,'read_json',lambda p,default:deepcopy(reports.get((p.parent.name,p.name),reports.get(p.parent.name,{}))))
    monkeypatch.setattr(target,'digest',lambda p:'hash');monkeypatch.setattr(target,'closed',lambda sources:True)
    return reports

def test_accuracy_is_not_speed_or_completion(evidence):
    s=target.status('/unused');assert s['distinct_trajectory_verified'] and s['control_reset_verified'] and s['providers']==57
    assert s['reset_events']==24 and s['reset_lanes']==16
    assert not s['measurement_verified'] and not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']

@pytest.mark.parametrize('name,field,value',[
('private-actuation-v1','private_state_unchanged',False),('private-actuation-v1','bit_exact_c_float32',False),('private-actuation-v1','trace_replays',[]),
('batch16-distinct-v5','maximum_qvel_error',.00128),('batch16-distinct-v5','distinct_initial_states',4),('batch16-distinct-v5','passed',False),('batch16-distinct-v5','independent_original_c_verified',False),
('batch16-control-extra-v1','groups',[]),('batch16-control-extra-v1','pair_cases',0),
('batch16-control-v2','reset_lanes',15),('batch16-control-v2','reset_events',23),('batch16-control-v2','unreset_state_bit_exact',False),('batch16-control-v2','reset_targets_bit_exact',False),('batch16-control-v2','maximum_qvel_error',.002),('batch16-control-v2','trace_replays',[])])
def test_incomplete_gate_rejects_event_validation(evidence,name,field,value):
    evidence[name][field]=value
    assert not target.status('/unused')['control_reset_verified']

def test_changed_source_rejects_proof(evidence,monkeypatch):
    monkeypatch.setattr(target,'closed',lambda sources:False)
    assert not target.status('/unused')['distinct_trajectory_verified']


def test_reset_isolation_does_not_hide_failed_physics(evidence):
    a=evidence['batch16-control-v2'];a.update(passed=False,state='failed',maximum_qvel_error=.00236,error='Accuracy bounds exceeded',records=[dict(errors=[dict(passed=False)])]*3)
    evidence[('batch16-control-v2','diagnostic.json')]=dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac/mujoco_batch16_control_diagnostic.py'):'hash'},reset_events=24,reset_lanes=16,reset_isolation_bit_exact=True,control_inputs_bit_exact=True)
    s=target.status('/unused')
    assert s['reset_isolation_verified'] and s['reset_events']==24 and s['control_accuracy_failed']
    assert s['failed_environment_steps']==3 and s['control_maximum_qvel_error']==.00236
    assert not s['control_reset_verified'] and not s['complete_batched_physics_verified']
