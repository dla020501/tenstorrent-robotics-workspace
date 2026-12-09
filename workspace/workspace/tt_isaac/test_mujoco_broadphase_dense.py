"""A smaller gather formulation must retain complete, current pair evidence."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from . import mujoco_broadphase_dense as dense,mujoco_performance_status as status,web
from .decplm_parameter_world import digest
from .storage import write_json,read_json


@pytest.fixture
def proof(tmp_path,monkeypatch):
    d=tmp_path/'source_nominal/decplm/mujoco-broadphase/dense-v1';d.mkdir(parents=True)
    source=tmp_path/'source.py';source.write_text('current original-pair formulation')
    sources={str(source):digest(source)}
    cases=[]
    for i in range(64):
        p=d/f'case-{i}.npz';p.write_bytes(b'sealed CPU geometry and pair flags')
        cases.append(dict(case=i,passed=True,sha256=digest(p)))
    write_json(d/'reference.json',dict(passed=True,pairs=2402,groups=185,inputs_sha256=sources,cases=cases))
    monkeypatch.setattr(dense,'DATA',tmp_path/'source_nominal')
    monkeypatch.setattr(dense,'inputs',lambda:sources)
    monkeypatch.setattr(web,'DATA',tmp_path)
    return tmp_path,d,source


@pytest.mark.parametrize('change',['fixture','missing','duplicate','failed','source'])
def test_incomplete_cpu_proof_cannot_reach_export_or_device(proof,change,monkeypatch):
    _,d,_=proof;r=read_json(d/'reference.json')
    if change=='fixture':(d/'case-17.npz').write_bytes(b'changed')
    if change=='missing':r['cases'].pop()
    if change=='duplicate':r['cases'][17]['case']=16
    if change=='failed':r['cases'][17]['passed']=False
    if change=='source':monkeypatch.setattr(dense,'inputs',lambda:{'source':'changed'})
    write_json(d/'reference.json',r)
    with pytest.raises(ValueError):dense.checked_reference()


def test_cpu_proof_alone_is_not_native_or_integrated_speedup(proof):
    root,_,_=proof
    r=status.dense_broadphase(root)
    assert r['reference_verified'] and not r['native_numeric_verified']
    assert not r['integrated_speedup_verified'] and not r['task_success']


def test_cpu_only_dense_proof_cannot_construct_physical_world(proof,monkeypatch):
    from . import mujoco_dense_world as world
    def forbidden(*args):raise AssertionError('CPU-only proof reached physical base constructor')
    monkeypatch.setattr(world.MujocoAdaptiveWorld,'__init__',forbidden)
    with pytest.raises(ValueError,match='actual native proof'):world.MujocoDenseWorld()


def test_broadphase_download_allowlist(proof):
    client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-broadphase/reference.json').status_code==200
    assert client.get('/api/decplm/mujoco-broadphase/case-0.npz').status_code==404


def test_changed_native_graph_and_raw_output_revoke_proof(proof):
    root,d,source=proof;r=read_json(d/'reference.json');graph=d/'codegen/graph_0/main.py'
    graph.parent.mkdir(parents=True);graph.write_text('native one-hot selection')
    export=dict(reference_sha256=digest(d/'reference.json'),inputs_sha256=r['inputs_sha256'],graph_sha256=digest(graph))
    write_json(d/'export.json',export)
    cases=[]
    for case in r['cases']:
        p=d/f"actual-{case['case']}.npz";p.write_bytes(b'raw physical pair flags')
        cases.append(dict(case=case['case'],file=p.name,sha256=digest(p),passed=True))
    native=dict(passed=True,inputs_sha256=r['inputs_sha256'],reference_sha256=digest(d/'reference.json'),
        export_sha256=digest(d/'export.json'),graph_sha256=digest(graph),cases=cases)
    write_json(d/'native.json',native)
    assert status.dense_broadphase(root)['native_numeric_verified']
    graph.write_text('changed graph')
    assert not status.dense_broadphase(root)['native_numeric_verified']
    graph.write_text('native one-hot selection')
    assert status.dense_broadphase(root)['native_numeric_verified']
    (d/'actual-17.npz').write_bytes(b'changed pair flag')
    assert not status.dense_broadphase(root)['native_numeric_verified']
