"""Box support parity, provenance and known original-policy failure gates."""
from pathlib import Path
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .test_mujoco_nativeccd import proof
from .mujoco_nativeccd_box_status import status
from . import web


@pytest.fixture
def box_proof(proof):
    root,old,source=proof;d=old.with_name('nativeccd-box-v1');old.rename(d)
    r=read_json(d/'reference.json');r['cases']=r['cases'][:3020];r['tables']=132;write_json(d/'reference.json',r)
    c=read_json(d/'device-contract.json');c['cases']=c['cases'][:3020];c['reference_sha256']=digest(d/'reference.json');write_json(d/'device-contract.json',c)
    n=read_json(d/'native.json');n['cases']=n['cases'][:3020];n['contract_sha256']=digest(d/'device-contract.json');write_json(d/'native.json',n)
    return root,d,source


def test_box_component_cannot_grant_connected_scene_or_task_credit(box_proof):
    root,_,_=box_proof;v=status(root)
    assert v['cpu_verified'] and v['native_verified'] and v['native_cases']==3020
    assert not v['geometry']['verified'] and not v['connected']['verified'] and not v['task_success']


@pytest.mark.parametrize('change',['missing-case','warning','count','raw','source','oracle'])
def test_box_native_credit_requires_all_original_cases_and_closed_sources(box_proof,change):
    root,d,source=box_proof
    if change in ('raw','source','oracle'):
        p=source if change=='source' else d/('native-output.npz' if change=='raw' else 'oracle.so');p.write_bytes(b'changed')
    else:
        r=read_json(d/'native.json')
        if change=='missing-case':r['cases'].pop()
        if change=='warning':r['cases'][0]['stats'][3]=1
        if change=='count':r['cases'][0]['contacts']=2
        write_json(d/'native.json',r)
    assert not status(root)['native_verified']


def test_actual_original_box_callback_and_direct_native_geometry():
    v=status(ROOT/'outputs/tt_isaac')
    assert v['cpu_verified'] and v['native_verified'] and v['native_cases']==3020 and v['maximum_error']<1e-14
    assert v['geometry']['verified'] and v['geometry']['cases']==44 and v['geometry']['pair_cases']==2904
    assert not v['task_success']
    folder=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/nativeccd-box-connected-v1'
    n=read_json(folder/'native.json');row=next(r for r in n['cases'] if r['step']==776)
    assert row['passed'] and row['errors']['qvel']<1e-3 and row['all_original_broadphase_flags_exact']


@pytest.fixture
def failed_policy(tmp_path):
    base=tmp_path/'source_nominal/decplm';proof=base/'mujoco-adaptive/nativeccd-connected-v1/contract.json';write_json(proof,{'passed':True})
    folder=base/'rollouts/actual';write_json(folder/'task-contract.json',dict(backend='mujoco-g29-task-v1',inputs_sha256={str(proof):digest(proof)}))
    write_json(folder/'mujoco-prefix-audit.json',dict(state='checked',passed=False,counts={'physics':1},controls=200,
        first_failures=[dict(kind='physics',step=776)],contract_sha256=digest(folder/'task-contract.json')))
    return tmp_path,folder,proof


def test_known_same_backend_failure_rejects_relaunch_before_starting_process(failed_policy,monkeypatch):
    from .mujoco_g29_task_status import current_failure
    from .mujoco_g29_task_launch import launch
    data,_,_=failed_policy;assert current_failure(data)['physics_failures']==1
    monkeypatch.setattr('subprocess.run',lambda *a,**k:pytest.fail('Known failed backend must reject before launching/checking hardware'))
    with pytest.raises(HTTPException) as error:launch(web.DecplmRequest(physics_backend='mujoco-g29'),data,[])
    assert error.value.status_code==503


def test_failure_for_another_source_contract_cannot_block_new_backend(failed_policy):
    from .mujoco_g29_task_status import current_failure
    data,folder,proof=failed_policy;write_json(proof,{'passed':True,'new_backend':True})
    assert current_failure(data) is None


def test_box_evidence_downloads_allow_only_declared_json(tmp_path,monkeypatch):
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for folder,name in [('nativeccd-box-v1','native.json'),('nativeccd-box-scene-v1','audit.json'),('nativeccd-box-connected-v1','native.json')]:
        write_json(base/folder/name,{'passed':False})
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    for stage,name in [('runtime','native.json'),('geometry','audit.json'),('connected','native.json')]:
        assert client.get('/api/decplm/mujoco-mesh/nativeccd-box/'+stage+'/'+name).status_code==200
        assert client.get('/api/decplm/mujoco-mesh/nativeccd-box/'+stage+'/native-output.npz').status_code==404
