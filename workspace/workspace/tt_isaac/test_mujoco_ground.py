"""Loaded feet may use smaller storage only with complete actual native proof."""
import pytest
from fastapi.testclient import TestClient

from . import mujoco_ground_world as world,mujoco_ground_variant as variant,web
from .storage import read_json,write_json
from .decplm_parameter_world import digest


@pytest.mark.parametrize('active,tier',[
    ([], 'g0'),(['g0'],'g0'),(['g5'],'g0-g5'),(['g0','g5'],'g0-g5'),
    (['g14'],'full'),(['g0','g5','g138'],'full'),(['not-compiled'],'full')])
def test_storage_selection_preserves_every_other_active_group(active,tier):
    assert world.select_storage(active)==tier


def test_diagnostic_controls_and_baseline_cannot_drop_uncovered_contacts():
    assert world.select_storage(['g0'],force_ground=True)=='g0-g5'
    assert world.select_storage(['g0','g5'],ground_enabled=False)=='full'
    assert world.select_storage(['g0','g5'],force_full=True)=='full'
    assert world.select_storage(['g0','g5','g14'],force_ground=True)=='full'


@pytest.fixture
def cpu_proof(tmp_path,monkeypatch):
    d=tmp_path/'decplm/mujoco-adaptive/g0-g5-v1';d.mkdir(parents=True)
    source=tmp_path/'constraint.py';source.write_text('unchanged complete-model equations')
    raw=d/'ground-state-3.npz';raw.write_bytes(b'actual loaded-foot fixture')
    r=dict(passed=True,groups=['g0','g5'],contact_slots=70,constraint_rows=246,limit_rows=36,
        omitted_jacobian_and_target_exactly_zero=True,
        cases=[dict(case=i,scene_steps=32 if i>=3 else 8,active_ground_sphere_contacts=8 if i>=3 else 0) for i in range(6)],
        contact_cases=[dict(group=g) for g in ['g0','g5']],inputs_sha256={str(source):digest(source)},
        fixtures_sha256={raw.name:digest(raw)})
    write_json(d/'reference.json',r);monkeypatch.setattr(variant,'DATA',tmp_path)
    return d,source,raw


@pytest.mark.parametrize('changed',['lost-joint','missing-feet','missing-case','duplicate-case','missing-constraints','source','raw'])
def test_incomplete_foot_reference_rejected_before_export(cpu_proof,changed):
    d,source,raw=cpu_proof;r=read_json(d/'reference.json')
    if changed=='lost-joint':r['limit_rows']=0
    if changed=='missing-feet':r['cases'][3]['active_ground_sphere_contacts']=0
    if changed=='missing-case':r['cases'].pop()
    if changed=='duplicate-case':r['cases'][3]['case']=2
    if changed=='missing-constraints':r['contact_cases'].pop()
    if changed=='source':source.write_text('changed')
    if changed=='raw':raw.write_bytes(b'changed')
    write_json(d/'reference.json',r)
    with pytest.raises(ValueError):variant.checked_reference()


def test_cpu_only_foot_proof_cannot_open_physical_world(cpu_proof,monkeypatch):
    def forbidden(*args):raise AssertionError('CPU-only foot proof reached physical base constructor')
    monkeypatch.setattr(world.MujocoDenseWorld,'__init__',forbidden)
    with pytest.raises(ValueError,match='native export'):world.MujocoGroundWorld()


def test_ground_artifact_route_rejects_raw_inputs(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path)
    d=tmp_path/'source_nominal/decplm/mujoco-adaptive/g0-g5-v1'
    write_json(d/'reference.json',dict(passed=True));client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-ground/reference.json').status_code==200
    assert client.get('/api/decplm/mujoco-ground/ground-state-3.npz').status_code==404
