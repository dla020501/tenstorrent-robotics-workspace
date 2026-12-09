"""TGS web launches preserve child status and enforce current source proof."""
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from . import web,decplm_tgs_web_launch as launcher
from .storage import write_json,read_json


@pytest.fixture
def setup_api(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setattr(web,'children',[])
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    from . import decplm_dynamic_policy
    monkeypatch.setattr(decplm_dynamic_policy,'policy_descriptor',lambda root,identifier:dict(training_run=identifier))
    return tmp_path,TestClient(web.app)


def body(**kwargs):
    return dict(physics_backend='source-tgs',physics_profile=launcher.PROFILE,
        policy_training_run='runner-mutable-mass-gains-01',**kwargs)


def test_source_tgs_failure_cannot_spawn_physics(setup_api,monkeypatch):
    _,client=setup_api
    monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stderr='ValueError: stale source proof',stdout=''))
    def forbidden(*a,**k):raise AssertionError('Unverified TGS web request spawned a worker')
    monkeypatch.setattr(launcher.subprocess,'Popen',forbidden)
    response=client.post('/api/decplm/rollouts',json=body())
    assert response.status_code==503 and 'stale source proof' in response.json()['detail']


@pytest.mark.parametrize('change',[{'resume_from':'policy-old'},{'controls':751},{'policy_training_run':None},
    {'physics_profile':'nominal'},{'render_every':25},{'audit_broadphase':True},{'coupled_drives':True}])
def test_source_tgs_rejects_unsupported_request_before_gate(setup_api,monkeypatch,change):
    _,client=setup_api
    def forbidden(*a,**k):raise AssertionError('Invalid TGS launch reached gate process')
    monkeypatch.setattr(launcher.subprocess,'run',forbidden)
    payload=body();payload.update(change)
    assert client.post('/api/decplm/rollouts',json=payload).status_code==422


def test_source_tgs_launch_does_not_overwrite_fast_child_status(setup_api,monkeypatch):
    data,client=setup_api;calls=[]
    def gate(command,**kwargs):
        assert kwargs['env']['TT_ISAAC_DATA']==str(data/'source_nominal')
        assert kwargs['env']['TT_VISIBLE_DEVICES']=='0'
        return SimpleNamespace(returncode=0,stderr='',stdout='')
    monkeypatch.setattr(launcher.subprocess,'run',gate)
    def spawn(command,**kwargs):
        identifier=command[command.index('--id')+1];directory=data/'source_nominal/decplm/rollouts'/identifier
        write_json(directory/'status.json',dict(id=identifier,state='running',controls=1,pid=os.getpid()))
        calls.append(command);return SimpleNamespace(pid=os.getpid())
    monkeypatch.setattr(launcher.subprocess,'Popen',spawn)
    response=client.post('/api/decplm/rollouts',json=body(controls=400))
    assert response.status_code==202,response.text()
    identifier=response.json()['id']
    assert 'tt_isaac.decplm_tgs_web_run' in calls[0]
    assert calls[0][calls[0].index('--controls')+1]=='400'
    directory=data/'source_nominal/decplm/rollouts'/identifier
    assert read_json(directory/'launch.json')['state']=='starting'
    actual=client.get('/api/decplm/rollouts/'+identifier).json()
    assert actual['state']=='running' and actual['controls']==1
    from .decplm_jobs import recent_rollouts
    assert len(recent_rollouts(data))==1
    assert client.post('/api/decplm/rollouts',json=body()).status_code==409


def test_pending_sdk_profile_reserves_device_before_any_child(setup_api,monkeypatch):
    _,client=setup_api
    monkeypatch.setattr(web,'read_parameter_validation_owners',lambda root:[dict(component='tgs_sdk',state='waiting',live=True)])
    def forbidden(*args,**kwargs):raise AssertionError('Reserved device reached the launch gate')
    monkeypatch.setattr(launcher.subprocess,'run',forbidden)
    assert client.post('/api/decplm/rollouts',json=body()).status_code==409


def test_sdk_evidence_downloads_allow_only_known_artifacts(setup_api):
    data,client=setup_api
    directory=data/'source_nominal/decplm/tgs-sdk-profile'
    write_json(directory/'preflight.json',dict(passed=True,native_parameter_integration_verified=False))
    response=client.get('/api/decplm/physics-bindings/solver-preflight.json')
    assert response.status_code==200 and response.json()['native_parameter_integration_verified'] is False
    assert client.get('/api/decplm/physics-bindings/solver-native.json').status_code==404
    assert client.get('/api/decplm/physics-bindings/scene.usdc').status_code==404
