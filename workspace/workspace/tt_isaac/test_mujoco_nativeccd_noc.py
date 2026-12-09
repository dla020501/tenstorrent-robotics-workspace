"""Source-closed NoC build/device gates and exclusive queue status semantics."""
import copy
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from . import mujoco_nativeccd_noc_status as reader,web


@pytest.fixture
def proof(tmp_path):
    original=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/nativeccd-noc-v1'
    c=read_json(original/'device-contract.json');r=read_json(original/'reference.json')
    for name in ('reference.json','audit.json',*c['outputs_sha256']):(tmp_path/name).symlink_to(original/name)
    write_json(tmp_path/'device-contract.json',c)
    output=tmp_path/'native-output.npz';output.write_bytes(b'unit-test transport record')
    cases=[dict(case=i,passed=True,contacts=row['expected_contacts'],expected_contacts=row['expected_contacts'],maximum_error=0.,
        stats=[1.,0.,0.,0.,float(row['expected_contacts']),0.,112864.,0.,1.,2.]) for i,row in enumerate(r['cases'])]
    n=dict(state='checked',passed=True,native_verified=True,device=0,pid=-1,cases=cases,sources_sha256=c['sources_sha256'],
        contract_sha256=digest(tmp_path/'device-contract.json'),output_sha256=digest(output),maximum_error=0.,
        transport_reads=1633,transport_hits=3266)
    write_json(tmp_path/'native.json',n)
    return tmp_path,c,n


def test_complete_detector_fixture_credit_does_not_grant_scene_speed_or_task(proof):
    folder,_,_=proof;r=reader.status(folder,True)
    assert r['cross_compile_verified'] and r['native_verified'] and not r['live']
    assert not any(r[k] for k in ('connected_physics_verified','speedup_verified','task_success'))


@pytest.mark.parametrize('change',['cpu','source','compiler','header','object','stack','coverage','warning','address','count','raw','error','totals','contract'])
def test_no_native_credit_for_incomplete_or_stale_noc_evidence(proof,change):
    folder,c,n=proof;cpu=True
    if change=='cpu':cpu=False
    if change=='source':c['sources_sha256'][str(ROOT/'tt_isaac/mujoco_nativeccd_noc_device.py')]='changed'
    if change=='compiler':c['compiler_sha256']='changed'
    if change=='header':c['header_dependencies_sha256']={'/missing/header':'changed'}
    if change=='object':c['outputs_sha256']['packed-bh.o']='changed'
    if change=='stack':c['kernels']['geometry']['all_emitted_frame_sum_bytes']=7000
    if change=='coverage':n['cases'].pop()
    if change=='warning':n['cases'][0]['stats'][3]=1
    if change=='address':n['cases'][0]['stats'][7]=1
    if change=='count':n['cases'][0]['contacts']=2
    if change=='raw':(folder/'native-output.npz').write_bytes(b'changed')
    if change=='error':n['maximum_error']=1.
    if change=='totals':n['transport_reads']+=1
    if change=='contract':n['contract_sha256']='changed'
    write_json(folder/'device-contract.json',c)
    if change!='contract':n['contract_sha256']=digest(folder/'device-contract.json')
    write_json(folder/'native.json',n)
    assert not reader.status(folder,cpu)['native_verified']


def test_live_waiter_does_not_own_device_or_grant_native_credit(proof,monkeypatch):
    folder,_,n=proof;n.update(state='waiting-for-device',passed=False,native_verified=False,cases=[])
    write_json(folder/'native.json',n);monkeypatch.setattr(reader,'live',lambda *a:True)
    r=reader.status(folder,True)
    assert r['live'] and r['waiting_for_device'] and not r['device_active'] and not r['native_verified']


def test_live_device_owner_requires_acquired_lock_record(proof,monkeypatch):
    folder,_,n=proof;n.update(state='running',passed=False,native_verified=False,cases=[],device_lock_acquired_at='unit-test')
    write_json(folder/'native.json',n);monkeypatch.setattr(reader,'live',lambda *a:True)
    r=reader.status(folder,True)
    assert r['live'] and r['device_active'] and not r['waiting_for_device'] and not r['native_verified']


def test_scene_cannot_open_hardware_before_completed_detector_proof(monkeypatch):
    from . import mujoco_nativeccd_noc_scene as scene
    monkeypatch.setattr(scene,'checked_detector',lambda:None)
    monkeypatch.setattr(reader,'status',lambda *a:dict(native_verified=False))
    with pytest.raises(ValueError,match='completed physical1633'):scene.require_detector()


def test_actual_offline_noc_build_and_complete_scene_preparation():
    from .mujoco_nativeccd_noc_device import KERNELS
    folder=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'
    r=reader.status(folder/'nativeccd-noc-v1',True)
    assert r['cross_compile_verified'] and set(r['static_stack_bytes'])==set(KERNELS)
    assert all(0<n<=6144 for n in r['static_stack_bytes'].values())
    c=read_json(folder/'nativeccd-noc-scene-v1/contract.json')
    assert c['passed'] and len(c['cases'])==66 and c['pairs']==59 and c['pair_cases']==1298
    assert sum(row['kind']=='native-kinematics' for row in c['cases'])==15
    assert {row['group'] for row in c['cases']}=={'g26','g27','g137'}
    assert not c['native_verified'] and not c['connected_physics_verified']


def test_noc_device_routes_never_expose_objects_or_libraries(tmp_path,monkeypatch):
    folder=tmp_path/'source_nominal/decplm/mujoco-adaptive/nativeccd-noc-v1'
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    for name in ('device-contract.json','native.json'):
        write_json(folder/name,{'passed':False})
        assert client.get('/api/decplm/mujoco-mesh/reference/cad-transport/'+name).status_code==200
    for name in ('packed-bh.o','geometry-bh.su','native-output.npz','oracle.so'):
        assert client.get('/api/decplm/mujoco-mesh/reference/cad-transport/'+name).status_code==404


@pytest.mark.parametrize('owns_device',[False,True])
def test_web_device_owner_only_includes_noc_after_exclusive_lock(monkeypatch,owns_device):
    from . import mujoco_reference_status,mujoco_mesh_status
    data=ROOT/'outputs/tt_isaac';cad=copy.deepcopy(mujoco_reference_status.cad_transport(data))
    cad['device'].update(live=True,device_active=owns_device,pid=-12345,state='running' if owns_device else 'waiting-for-device')
    monkeypatch.setattr(mujoco_reference_status,'cad_transport',lambda _:cad)
    value=mujoco_mesh_status.status(data)
    assert bool(value['device'] and value['device'].get('pid')==-12345)==owns_device
