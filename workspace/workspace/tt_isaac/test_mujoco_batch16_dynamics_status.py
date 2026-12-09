from copy import deepcopy
import pytest
from . import mujoco_batch16_dynamics_status as target

@pytest.fixture
def evidence(monkeypatch):
    source=str(target.ROOT/'tt_isaac/mujoco_batch16_dynamics_audit.py')
    audit=dict(passed=True,sources_sha256={source:'hash'},batch_size=16,environments=160,distinct_cases=72,captured_programs=6,trace_replays=[5]*6,records=[dict(mode=m,bit_exact_batch4=True,private_state_unchanged=True,fields=list(range(36))) for m in ('eager','traced')])
    monkeypatch.setattr(target,'read_json',lambda p,default:deepcopy(audit) if p.name=='audit.json' else {})
    monkeypatch.setattr(target,'digest',lambda p:'hash')
    monkeypatch.setattr(target,'closed',lambda sources:True)
    return audit

def test_component_never_promotes_full_engine(evidence):
    s=target.status('/unused')
    assert s['articulated_verified'] and s['environments']==160
    assert not any(s[k] for k in ('complete_batched_physics_verified','trajectory_verified','measurement_verified','cpu_speedup_verified'))

@pytest.mark.parametrize('field,value',[('passed',False),('batch_size',4),('environments',80),('distinct_cases',71),('captured_programs',5),('trace_replays',[5]*5),('records',[]),('sources_sha256',{})])
def test_incomplete_evidence_rejected(evidence,field,value):
    evidence[field]=value
    assert not target.status('/unused')['articulated_verified']

def test_changed_source_rejected(evidence,monkeypatch):
    monkeypatch.setattr(target,'closed',lambda sources:False)
    assert not target.status('/unused')['articulated_verified']
