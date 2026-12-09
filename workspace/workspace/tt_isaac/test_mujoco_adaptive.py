"""Native contact specialization must never drop another active group."""
import pytest

from . import mujoco_adaptive_world as world,mujoco_contact_variant as variant
from .storage import read_json,write_json
from .decplm_parameter_world import digest


@pytest.mark.parametrize('active,expected',[
    ([], 'g0'),(['g0'],'g0'),(['g5'],'full'),(['g0','g5'],'full'),
    (['g0','g14','g138'],'full'),(['g0','not-compiled'],'full')])
def test_only_covered_native_groups_can_select_small_storage(active,expected):
    assert world.select_storage(active,['g0'])==expected


@pytest.fixture
def cpu_evidence(tmp_path,monkeypatch):
    directory=tmp_path/'decplm/mujoco-adaptive/g0-v1';directory.mkdir(parents=True)
    source=tmp_path/'original-constraint.py';source.write_bytes(b'full model equation')
    raw=directory/'constraints-inputs.npz';raw.write_bytes(b'sealed original full-model inputs')
    report=dict(passed=True,groups=['g0'],contact_slots=60,limit_rows=36,constraint_rows=216,
        cases=[dict(case=i) for i in range(3)],omitted_jacobian_and_target_exactly_zero=True,
        inputs_sha256={str(source):digest(source)},fixtures_sha256={raw.name:digest(raw)})
    write_json(directory/'reference.json',report);monkeypatch.setattr(variant,'DATA',tmp_path)
    return directory,source,raw


@pytest.mark.parametrize('change',['joint-rows','g0-capacity','source','raw-input'])
def test_incomplete_or_changed_full_model_variant_rejected(cpu_evidence,change):
    directory,source,raw=cpu_evidence
    if change in ('source','raw-input'):(source if change=='source' else raw).write_bytes(b'changed')
    else:
        r=read_json(directory/'reference.json')
        if change=='joint-rows':r['limit_rows']=0
        else:r.update(contact_slots=4,constraint_rows=48)
        write_json(directory/'reference.json',r)
    with pytest.raises(ValueError):variant.checked_reference()


def test_cpu_only_variant_never_reaches_physical_world(cpu_evidence,monkeypatch):
    def forbidden(*args):raise AssertionError('CPU-only proof reached device constructor')
    monkeypatch.setattr(world.MujocoPhaseWorld,'__init__',forbidden)
    with pytest.raises(ValueError,match='native export'):world.MujocoAdaptiveWorld()


def test_runtime_input_mapping_must_match_sealed_reference(tmp_path,monkeypatch):
    c=dict(groups=['g0'],input_leaves=[1,2,3]);write_json(tmp_path/'contract.json',c)
    monkeypatch.setattr(variant,'checked_native',lambda:(tmp_path,dict(cases=[])))
    monkeypatch.setattr(variant,'checked_reference',lambda:dict(groups=['g0'],input_leaves=[9,2,3]))
    with pytest.raises(ValueError,match='sealed CPU contract'):world.require_variant()
