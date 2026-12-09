"""Native CCD parity requires source/raw closure and cannot grant task credit."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_nativeccd_status import status
from . import web


@pytest.fixture
def proof(tmp_path):
    d=tmp_path/'source_nominal/decplm/mujoco-adaptive/nativeccd-os-v1';d.mkdir(parents=True)
    source=tmp_path/'original.c';source.write_text('original complete equations')
    sources={str(source):digest(source)}
    names=['all-cases.npz','geometry.npz','portable.so','oracle.so','device-cpu-output.npz','device.so','device-bh.elf','device-bh.su','native-output.npz']
    for name in names:(d/name).write_bytes(b'fixture-'+name.encode())
    rows=[dict(case=i,passed=True) for i in range(4112)]
    write_json(d/'reference.json',dict(passed=True,tables=144,warning_cases=0,cases=rows,sources_sha256=sources,recorded_sources_sha256=sources,
        oracle_sources_sha256=sources,output_sha256=digest(d/'all-cases.npz'),geometry_sha256=digest(d/'geometry.npz'),
        library_sha256=digest(d/'portable.so'),oracle_sha256=digest(d/'oracle.so')))
    c=dict(passed=True,cases=rows,sources_sha256=sources,reference_sha256=digest(d/'reference.json'),
        expected_sha256=digest(d/'all-cases.npz'),geometry_sha256=digest(d/'geometry.npz'),
        cpu_output_sha256=digest(d/'device-cpu-output.npz'),library_sha256=digest(d/'device.so'),
        cross_compile=dict(passed=True,elf_sha256=digest(d/'device-bh.elf'),stack_sha256=digest(d/'device-bh.su'),all_emitted_frame_sum_bytes=4272))
    write_json(d/'device-contract.json',c)
    cases=[dict(case=i,passed=True,contacts=1,expected_contacts=1,maximum_error=1e-16,stats=[3,5,0,0,1,-.01,112864,0]) for i in range(4112)]
    write_json(d/'native.json',dict(state='checked',passed=True,native_verified=True,sources_sha256=sources,contract_sha256=digest(d/'device-contract.json'),
        output_sha256=digest(d/'native-output.npz'),cases=cases,maximum_error=1e-16))
    return tmp_path,d,source


def test_component_parity_does_not_grant_scene_or_task_credit(proof):
    root,_,_=proof;v=status(root)
    assert v['cpu_verified'] and v['explicit_workspace_verified'] and v['native_verified']
    assert not v['geometry']['verified'] and not v['connected']['verified']
    assert not v['full_physics_integration_verified'] and not v['task_success'] and not v['live']


@pytest.mark.parametrize('change',['source','raw','geometry','stack','missing-case','duplicate-case','warnings','error','count','workspace','contract'])
def test_incomplete_stale_or_invalid_native_evidence_revokes_credit(proof,change):
    root,d,source=proof
    if change in {'source','raw','geometry','stack'}:
        p=source if change=='source' else d/{'raw':'native-output.npz','geometry':'geometry.npz','stack':'device-bh.su'}[change]
        p.write_bytes(b'changed')
    else:
        n=read_json(d/'native.json')
        if change=='missing-case':n['cases'].pop()
        if change=='duplicate-case':n['cases'][1]['case']=0
        if change=='warnings':n['cases'][0]['stats'][3]=1
        if change=='error':n['cases'][0]['maximum_error']=.001
        if change=='count':n['cases'][0]['contacts']=0
        if change=='workspace':n['cases'][0]['stats'][6]=200000
        if change=='contract':n['contract_sha256']='stale'
        write_json(d/'native.json',n)
    assert not status(root)['native_verified']


def test_actual_pinned_original_source_and_native_geometry_parity():
    v=status(ROOT/'outputs/tt_isaac')
    assert v['cpu_verified'] and v['explicit_workspace_verified'] and v['native_verified']
    assert v['native_cases']==4112 and v['maximum_error']<=1e-14 and v['workspace_device_bytes']==112864
    assert v['geometry']['verified'] and v['geometry']['cases']==69 and v['geometry']['pair_cases']==3312
    assert not v['task_success']


def test_policy_gate_rejects_sat_scene_and_isolated_ccd_evidence(monkeypatch):
    from . import mujoco_mesh_status
    from .mujoco_g29_task_env import checked_ready
    monkeypatch.setattr(mujoco_mesh_status,'status',lambda _:dict(connected_physics_verified=True,
        nativeccd=dict(native_verified=True,geometry=dict(verified=True),connected=dict(verified=False))))
    with pytest.raises(ValueError,match='original-C CCD64-step'):checked_ready(ROOT/'outputs/tt_isaac/source_nominal')


def test_ccd_evidence_routes_allow_only_declared_json(tmp_path,monkeypatch):
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for folder,name in [('nativeccd-os-v1','device-contract.json'),('nativeccd-scene-v1','audit.json'),('nativeccd-connected-v1','native.json')]:
        write_json(base/folder/name,{'passed':False});(base/folder/'native-output.npz').write_bytes(b'raw')
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    for stage,name in [('runtime','device-contract.json'),('geometry','audit.json'),('connected','native.json')]:
        assert client.get('/api/decplm/mujoco-mesh/nativeccd/'+stage+'/'+name).status_code==200
        assert client.get('/api/decplm/mujoco-mesh/nativeccd/'+stage+'/native-output.npz').status_code==404
    assert client.get('/api/decplm/mujoco-mesh/nativeccd/unknown/native.json').status_code==404
