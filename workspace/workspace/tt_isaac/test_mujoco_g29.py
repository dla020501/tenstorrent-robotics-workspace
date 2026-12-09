"""All-pair collision proof and loaded solver rows cannot grant task credit."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from . import mujoco_g29_status as status,web


@pytest.fixture
def proof(tmp_path):
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive';graph=base/'g29-v1';runtime=base/'g29-rowmajor-v1'
    graph.mkdir(parents=True);runtime.mkdir();source=tmp_path/'source.py';source.write_text('all36 original pairs')
    geometry=graph/'geometry.npz';geometry.write_bytes(b'unchanged vertices');cases=[]
    for i in range(11):
        for name in (f'input-{i}.npz',f'reference-{i}.npz'):(graph/name).write_bytes(b'actual fixture')
        cases.append(dict(case=i,passed=True,input_file=f'input-{i}.npz',input_sha256=digest(graph/f'input-{i}.npz'),
            output_file=f'reference-{i}.npz',output_sha256=digest(graph/f'reference-{i}.npz')))
    write_json(graph/'reference.json',dict(passed=True,pairs=36,contact_slots=144,cases=cases,sources_sha256={str(source):digest(source)},
        recorded_sources_sha256={str(source):digest(source)},geometry_sha256=digest(geometry)))
    main=graph/'codegen/graph_0/main.py';main.parent.mkdir(parents=True);main.write_text('native graph')
    sources={str(source):digest(source)}
    write_json(graph/'export.json',dict(passed=True,all_rewritten_cpu_cases_verified=True,sources_sha256=sources,
        reference_sha256=digest(graph/'reference.json'),graph_sha256=digest(main)))
    helper=tmp_path/'repeat.py';helper.write_text('same values, row-major padding')
    native_cases=[]
    for i in range(11):
        p=runtime/f'actual-{i}.npz';p.write_bytes(b'actual device arrays')
        native_cases.append(dict(case=i,passed=True,file=p.name,sha256=digest(p)))
    write_json(runtime/'native.json',dict(passed=True,sources_sha256=sources,runtime_sources_sha256={str(helper):digest(helper)},
        export_sha256=digest(graph/'export.json'),graph_sha256=digest(main),large_repeat_calls=22,cases=native_cases))
    return tmp_path,graph,runtime,source,helper


def test_collision_proof_stays_distinct_from_solver_connected_and_task(proof):
    root,*_=proof;value=status.status(root)
    assert value['cpu_verified'] and value['export_verified'] and value['native_verified']
    assert value['pairs']==36 and value['contact_slots']==144 and value['native_cases']==11
    assert not value['solver_native_verified'] and not value['connected_physics_verified'] and not value['task_success']


@pytest.mark.parametrize('changed',['source','geometry','graph','runtime-helper','raw','case','export'])
def test_stale_or_incomplete_collision_evidence_revokes_native_credit(proof,changed):
    root,graph,runtime,source,helper=proof
    if changed=='case':
        r=read_json(runtime/'native.json');r['cases'].pop();write_json(runtime/'native.json',r)
    elif changed=='export':
        r=read_json(runtime/'native.json');r['export_sha256']='old';write_json(runtime/'native.json',r)
    else:
        target={'source':source,'geometry':graph/'geometry.npz','graph':graph/'codegen/graph_0/main.py',
            'runtime-helper':helper,'raw':runtime/'actual-4.npz'}[changed]
        target.write_bytes(b'changed')
    assert not status.status(root)['native_verified']


def test_loaded_g29_fixture_is_a_full_model_constraint_stress_case():
    root=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/g29-solver-v1'
    r=read_json(root/'reference.json')
    assert r['passed'] and len(r['cases'])==4 and r['constraint_rows']==24336 and r['contact_slots']==8100
    witness=r['cases'][3]
    assert witness['kind']=='static-loaded-g29-constraint-witness' and witness['max_c_qacc_error'] is None
    assert not r['task_success'] and not r['full_physics_integration_verified']
    with np.load(root/'metadata.npz') as a:indices=a['indices'].copy()
    with np.load(root/'case-3-constraint-reference.npz') as a:
        slots=np.flatnonzero((indices>=8128)&(indices<8272));rows=36+(slots[:,None]*3+np.arange(3)).ravel()
        assert len(slots)==144 and np.any(a['efc_J'][rows]) and np.any(a['efc_aref'][rows])
    with np.load(root/'force-expansion.npz') as a:
        assert len(a['input'])==24336 and len(a['actual'])==37521
        np.testing.assert_array_equal(a['expected'],a['actual'])


def test_g29_artifact_routes_are_stage_and_name_allowlisted(tmp_path,monkeypatch):
    folder=tmp_path/'source_nominal/decplm/mujoco-adaptive/g29-rowmajor-v1';folder.mkdir(parents=True)
    write_json(folder/'native.json',{'passed':False});(folder/'actual-0.npz').write_bytes(b'raw')
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-g29/runtime/native.json').status_code==200
    assert client.get('/api/decplm/mujoco-g29/runtime/actual-0.npz').status_code==404
    assert client.get('/api/decplm/mujoco-g29/collision/native.json').status_code==404


def test_large_edge_repeat_uses_logical_storage_instead_of21gb_padding():
    from .large_repeat_runtime import LargeRepeatTTNN
    calls=[]
    class Tensor:
        shape=(36,1,378,1,3)
    class FakeTT:
        ROW_MAJOR_LAYOUT='row-major'
        def to_layout(self,value,layout):calls.append(('layout',layout));return value
        def repeat(self,value,repeats,**kw):calls.append(('repeat',tuple(repeats)));return 'same-values'
    runtime=LargeRepeatTTNN(FakeTT())
    assert runtime.repeat(Tensor(),(1,378,1,1,1))=='same-values'
    assert calls==[('layout','row-major'),('repeat',(1,378,1,1,1))]
    assert runtime.large_repeat_calls==1
    assert 36*378*378*32*32*4==21069103104
    assert 36*378*378*3*4==61725888


def test_all_three_current_mesh_components_and_loaded_solver_rows():
    from .mujoco_mesh_status import component
    root=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'
    for group,pairs,slots in [('g29',36,144),('g30',36,144),('g31',72,72)]:
        r=component(root,group)
        assert r['cpu_verified'] and r['native_verified'] and r['pairs']==pairs and r['contact_slots']==slots
        assert r['native_cases']==11 and not r['task_success']
    folder=root/'g293031-solver-v1';reference=read_json(folder/'reference.json')
    assert reference['passed'] and reference['constraint_rows']==24984 and reference['contact_slots']==8316
    assert len(reference['cases'])==6
    with np.load(folder/'metadata.npz') as a:indices=a['indices'].copy()
    for case,begin,end in [(3,8128,8272),(4,8272,8416),(5,8416,8488)]:
        with np.load(folder/f'case-{case}-constraint-reference.npz') as a:
            selected=np.flatnonzero((indices>=begin)&(indices<end));rows=36+(selected[:,None]*3+np.arange(3)).ravel()
            assert len(selected)==end-begin and np.any(a['efc_J'][rows]) and np.any(a['efc_aref'][rows])


def test_corrected_policy_adapter_reuses_original_observations_rewards_and_contacts():
    from .mujoco_g29_task_env import MujocoTaskEnv
    from .decplm_env import DecplmNpuEnv
    assert MujocoTaskEnv.step is DecplmNpuEnv.step
    assert MujocoTaskEnv.observations is DecplmNpuEnv.observations
    assert MujocoTaskEnv._contacts is DecplmNpuEnv._contacts


def test_new_policy_preset_rejects_resume_and_non_nominal_physics_before_launch(tmp_path):
    from .mujoco_g29_task_launch import launch
    from fastapi import HTTPException
    request=web.DecplmRequest(physics_backend='mujoco-g29',resume_from='old-backend')
    with pytest.raises(HTTPException) as error:launch(request,tmp_path,[])
    assert error.value.status_code==422


def test_current_mesh_prefix_and_host_gjk_proof_do_not_open_the_policy_gate():
    from .mujoco_mesh_status import status as mesh_status
    from .mujoco_g29_task_env import checked_ready
    value=mesh_status(ROOT/'outputs/tt_isaac')
    assert value['collision_native_verified'] and value['solver_native_verified'] and value['connected_source_current']
    assert value['connected_prefix_verified'] and value['connected_passed_own_state_steps']==52
    assert value['connected_failed_own_state_steps']==1 and value['connected_own_state_steps']==53
    assert value['nativeccd_host_verified'] and value['nativeccd_native_verified']
    assert value['nativeccd']['native_cases']==4112 and value['nativeccd']['geometry']['verified']
    assert not value['connected_physics_verified'] and not value['task_success']
    if value['nativeccd']['connected']['verified']:
        assert checked_ready(ROOT/'outputs/tt_isaac/source_nominal')['contract']['inputs_sha256']
    else:
        with pytest.raises(ValueError,match='complete current'):checked_ready(ROOT/'outputs/tt_isaac/source_nominal')
