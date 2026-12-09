"""CPU-only evidence must stay separate and lose credit on stale inputs."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_reference_status import cpu_task,cad_transport
from . import web


@pytest.fixture
def reference(tmp_path):
    folder=tmp_path/'source_nominal/decplm/mujoco-adaptive/cpu-task-reference-v1'
    source=tmp_path/'source';source.write_bytes(b'source')
    names=('trajectory.npz','trajectory.json','initial.npz')
    for name in names:write_json(folder/name,{'raw':True})
    predicates=dict(pinch_success=True,lift_success=False,move_success=False,task_success=False)
    write_json(folder/'reference.json',dict(passed=True,state='finished',controls=750,physics_steps=3000,
        sources_sha256={str(source):digest(source)},reference_task_predicates=predicates,
        output_sha256=digest(folder/names[0]),trajectory_sha256=digest(folder/names[1]),initial_sha256=digest(folder/names[2])))
    write_json(folder/'audit.json',dict(passed=True,reference_sha256=digest(folder/'reference.json'),
        auditor_sha256=digest(ROOT/'tt_isaac/mujoco_cpu_task_audit.py'),controls=750,physics_steps=3000,
        geometry_predicates_recomputed=True,initial_interface_controls=20,native_comparison_sources_sha256={str(source):digest(source)},
        reference_task_predicates=predicates,maximum_lift_hold_seconds=0))
    return tmp_path,folder,source


def test_cpu_reference_pass_does_not_grant_native_task_or_fallback(reference):
    root,_,_=reference;r=cpu_task(root)
    assert r['verified'] and r['controls']==750
    assert r['reference_task_predicates']['pinch_success'] and not r['reference_task_predicates']['lift_success']
    assert not r['task_success'] and not r['npu_task_success'] and not r['physics_cpu_fallback']


@pytest.mark.parametrize('change',['source','trajectory','audit-source','native-record','predicates','prefix'])
def test_reference_credit_requires_complete_closed_sources_outputs_and_audit(reference,change):
    root,folder,source=reference
    if change=='source':source.write_bytes(b'changed')
    elif change=='trajectory':write_json(folder/'trajectory.npz',{'changed':True})
    else:
        a=read_json(folder/'audit.json')
        if change=='audit-source':a['auditor_sha256']='wrong'
        if change=='native-record':a['native_comparison_sources_sha256']={str(source):'wrong'}
        if change=='predicates':a['reference_task_predicates']['lift_success']=True
        if change=='prefix':a['controls']=749
        write_json(folder/'audit.json',a)
    assert not cpu_task(root)['verified']


def test_actual_cpu_reference_and_cad_evidence_scope():
    root=ROOT/'outputs/tt_isaac';cpu=cpu_task(root);cad=cad_transport(root)
    assert cpu['verified'] and cpu['initial_interface_controls']==20
    assert not cpu['reference_task_predicates']['task_success']
    assert cad['cpu_verified'] and cad['cases']==1633 and cad['pairs']==59
    assert cad['all_model_raw_vertices']==1184344 and cad['cache_bytes']==4096
    assert cad['maximum_error']<1e-14 and cad['transport_reads']>0 and cad['transport_hits']>0
    assert cad['device']['cross_compile_verified']
    assert not any(cad[k] for k in ('connected_physics_verified','speedup_verified','task_success'))


@pytest.mark.parametrize('change',['case-count','case-id','warning','count','output','source','packet-audit','audit-source'])
def test_cad_credit_requires_complete_case_coverage_and_packet_replay(tmp_path,change):
    root=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/nativeccd-noc-v1'
    folder=tmp_path/'source_nominal/decplm/mujoco-adaptive/nativeccd-noc-v1';folder.mkdir(parents=True)
    r=read_json(root/'reference.json');a=read_json(root/'audit.json')
    if change=='case-count':r['cases'].pop()
    if change=='case-id':r['cases'][0]['case']=1
    if change=='warning':r['cases'][0]['warnings'][0]=1
    if change=='count':r['cases'][0]['contacts'][0]=2
    if change=='source':r['sources_sha256']={'/missing/source':'wrong'}
    if change=='packet-audit':a['packet_abi_replayed']=False
    if change=='audit-source':a['auditor_sha256']='wrong'
    for name,sha in r['outputs_sha256'].items():(folder/name).symlink_to(root/name)
    if change=='output':r['outputs_sha256']['geometry.npz']='wrong'
    write_json(folder/'reference.json',r);a['reference_sha256']=digest(folder/'reference.json');write_json(folder/'audit.json',a)
    assert not cad_transport(tmp_path)['cpu_verified']


def test_reference_routes_only_expose_declared_json(tmp_path,monkeypatch):
    root=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    for stage,folder in [('cpu-task','cpu-task-reference-v1'),('cad-transport','nativeccd-noc-v1')]:
        for name in ('reference.json','audit.json'):
            write_json(root/folder/name,{'passed':False})
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==200
        for name in ('geometry.npz','all-cases.npz','trajectory.npz','cached.so'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==404
