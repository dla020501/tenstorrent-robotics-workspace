"""Original-policy wiring must preserve source contracts and evidence boundaries."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
from fastapi import HTTPException

from . import mujoco_task_env as env,mujoco_task_run as runner,mujoco_task_status as status,mujoco_task_launch as launcher,web
from .decplm_env import DecplmNpuEnv
from .decplm_parameter_world import digest
from .storage import write_json,read_json


def test_original_control_observation_reward_methods_are_reused():
    for name in ('step','observations','rewards','_contacts','_sync_state'):
        assert getattr(env.MujocoTaskEnv,name) is getattr(DecplmNpuEnv,name)


def test_missing_native_physics_proof_blocks_task_before_setup(monkeypatch,tmp_path):
    from . import mujoco_performance_status as perf
    monkeypatch.setattr(perf,'experiments',lambda p:[])
    monkeypatch.setattr(perf,'variant',lambda *a,**k:None)
    def forbidden(*a,**k):raise AssertionError('Missing proof reached model/device setup')
    monkeypatch.setattr(env.MuJoCoVectorEnv,'__init__',forbidden)
    with pytest.raises(ValueError,match='complete interleaved'):env.MujocoTaskEnv(tmp_path)


def test_changed_task_contract_blocks_before_worker_construction(monkeypatch,tmp_path):
    monkeypatch.setattr(runner,'DATA',tmp_path)
    source=tmp_path/'physical.py';source.write_text('original')
    d=runner.directory('task-test');write_json(d/'task-contract.json',dict(id='task-test',backend='mujoco-ground-task-v1',inputs_sha256={str(source):digest(source)}))
    assert runner.checked_contract('task-test')
    source.write_text('changed')
    with pytest.raises(ValueError,match='source/input changed'):runner.checked_contract('task-test')


def test_new_backend_checkpoint_cannot_resume_through_legacy_loader(monkeypatch,tmp_path):
    from . import decplm_checkpoint as legacy
    monkeypatch.setattr(legacy,'provenance',lambda p:dict(model='same'))
    metadata=dict(version=2,physics_backend='native-ttnn',physics_cpu_fallback=False,
        provenance=dict(model='same',mujoco_task_env='new explicit backend identity'))
    file=tmp_path/'checkpoint.npz';np.savez(file,metadata=np.frombuffer(json.dumps(metadata).encode(),dtype='uint8'))
    with pytest.raises(ValueError,match='observation contract changed'):legacy.load(file,tmp_path)


@pytest.mark.parametrize('change',[{'resume_from':'old'},{'policy_training_run':'other'},
    {'physics_profile':'mass-gains-events'},{'controls':751},{'audit_broadphase':True},{'coupled_drives':True}])
def test_mujoco_preset_rejects_other_profiles_before_gate_or_spawn(tmp_path,monkeypatch,change):
    def forbidden(*a,**k):raise AssertionError('Unsupported request reached a process')
    monkeypatch.setattr(launcher.subprocess,'run',forbidden)
    request=web.DecplmRequest(physics_backend='mujoco-ground',**change)
    with pytest.raises(HTTPException) as error:launcher.launch(request,tmp_path,[])
    assert error.value.status_code==422


def test_failed_gate_cannot_spawn_a_task(tmp_path,monkeypatch):
    monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stderr='stale native proof',stdout=''))
    def forbidden(*a,**k):raise AssertionError('Rejected proof spawned a task')
    monkeypatch.setattr(launcher.subprocess,'Popen',forbidden)
    with pytest.raises(HTTPException) as error:launcher.launch(web.DecplmRequest(physics_backend='mujoco-ground'),tmp_path,[])
    assert error.value.status_code==503 and not list(tmp_path.iterdir())


def test_launch_record_never_overwrites_fast_child_status(tmp_path,monkeypatch):
    monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='',stderr=''))
    def child(command,**kwargs):
        identifier=command[command.index('--id')+1]
        write_json(tmp_path/'source_nominal/decplm/rollouts'/identifier/'status.json',dict(state='running',controls=3,pid=4321))
        return SimpleNamespace(pid=4320)
    monkeypatch.setattr(launcher.subprocess,'Popen',child)
    result=launcher.launch(web.DecplmRequest(physics_backend='mujoco-ground'),tmp_path,[])
    p=tmp_path/'source_nominal/decplm/rollouts'/result['id']
    assert read_json(p/'status.json')['controls']==3 and read_json(p/'launch.json')['pid']==4320


@pytest.fixture
def completed(tmp_path):
    d=tmp_path/'task';d.mkdir();source=tmp_path/'source.py';source.write_text('source')
    write_json(d/'task-contract.json',dict(backend='mujoco-ground-task-v1',inputs_sha256={str(source):digest(source)}))
    write_json(d/'status.json',dict(state='finished',controls=1))
    names=['checkpoint.npz','states.npz','worker.log','policy-00001.npz']+[f'physics/step-{i:05d}.npz' for i in range(1,5)]
    for name in names:
        p=d/name;p.parent.mkdir(exist_ok=True);p.write_bytes(b'actual-record-fixture')
    manifest={n:digest(d/n) for n in names};write_json(d/'record-manifest.json',manifest)
    np.savez(d/'cpu-physics-comparison.npz',actual=np.zeros((4,111)))
    write_json(d/'trajectory-audit.json',dict(passed=True))
    write_json(d/'mujoco-task-audit.json',dict(passed=True,controls=1,physics_steps=4,
        contract_sha256=digest(d/'task-contract.json'),same_input_dynamics_verified=True,
        original_policies_verified=True,original_controller_verified=True,all_original_broadphase_flags_exact=True,
        geometry_audit_passed=True,original_task_success_verified=False,
        manifest_sha256=digest(d/'record-manifest.json'),comparison_sha256=digest(d/'cpu-physics-comparison.npz'),
        geometry_audit_sha256=digest(d/'trajectory-audit.json')))
    return d,source


@pytest.mark.parametrize('changed',[None,'source','physics','manifest-missing-step','audit-controls'])
def test_task_execution_credit_requires_current_complete_raw_evidence(completed,changed):
    d,source=completed
    if changed=='source':source.write_text('changed')
    if changed=='physics':(d/'physics/step-00003.npz').write_bytes(b'changed')
    if changed=='manifest-missing-step':
        m=read_json(d/'record-manifest.json');m.pop('physics/step-00003.npz');write_json(d/'record-manifest.json',m)
        a=read_json(d/'mujoco-task-audit.json');a['manifest_sha256']=digest(d/'record-manifest.json');write_json(d/'mujoco-task-audit.json',a)
    if changed=='audit-controls':
        a=read_json(d/'mujoco-task-audit.json');a['controls']=2;write_json(d/'mujoco-task-audit.json',a)
    r=status.read_run(d)
    assert r['execution_verified']==(changed is None) and not r['task_success_verified']


def test_prefix_pass_never_grants_complete_execution_or_success(completed):
    d,_=completed;(d/'mujoco-task-audit.json').unlink()
    write_json(d/'mujoco-prefix-audit.json',dict(passed=True,prefix_only=True,controls=1,physics_steps=4))
    r=status.read_run(d)
    assert not r['execution_verified'] and not r['task_success_verified']
