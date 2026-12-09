"""Missing or modified patch evidence must be rejected before hardware setup."""
import pytest

from . import decplm_patch_native as native
from . import decplm_patch_tensor_reference as tensor
from .decplm_parameter_world import digest
from .storage import write_json


def test_missing_full_scene_reference_cannot_export_or_run(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'DATA',tmp_path)
    for action in (native.export,native.native):
        with pytest.raises(ValueError,match='complete full-scene and source-behavior patch evidence'):action()


@pytest.mark.parametrize('changed',['source','fixture','source_report','missing_scene_batch'])
def test_changed_patch_evidence_rejects_before_native_setup(tmp_path,monkeypatch,changed):
    monkeypatch.setattr(native,'DATA',tmp_path)
    directory=tmp_path/'decplm/tgs-contact';directory.mkdir(parents=True)
    source=directory/'source.txt';source.write_text('validated physical patch implementation')
    fixtures=directory/'tensor-fixtures';fixtures.mkdir()
    fixture=fixtures/'full-0-00.npz';fixture.write_bytes(b'complete original managers fixture')
    original=dict(passed=True,full_scene_steps=8,source_behavior_cases=80,
                  inputs_sha256={},fixtures_sha256={})
    write_json(directory/'reference.json',original)
    reference=dict(passed=True,full_scene_steps=8,manager_count=2402,batch=tensor.BATCH,behavior_cases=31,
        source_reference_sha256=digest(directory/'reference.json'),inputs_sha256={str(source):digest(source)},
        fixtures_sha256={},behavior=[dict(file='behavior.npz',passed=True)],full_scene=[])
    for step in range(8):
        batches=[]
        for index,start in enumerate(range(0,2402,tensor.BATCH)):
            name=f'full-{step}-{index:02d}.npz';(fixtures/name).write_bytes(b'validated original managers')
            batches.append(dict(passed=True,file=name,first_manager=start,managers=min(tensor.BATCH,2402-start)))
        reference['full_scene'].append(dict(passed=True,step=step,managers=2402,batches=batches))
    (fixtures/'behavior.npz').write_bytes(b'source memory and boundary cases')
    reference['fixtures_sha256']={p.name:digest(p) for p in fixtures.iterdir()}
    write_json(directory/'tensor-reference.json',reference)
    assert native.checked()[1]==reference
    if changed=='source':source.write_text('different anchor persistence law')
    elif changed=='fixture':fixture.write_bytes(b'different original scene contacts')
    elif changed=='source_report':write_json(directory/'reference.json',{**original,'state':'replaced'})
    else:
        reference['full_scene'][7]['batches'].pop()
        write_json(directory/'tensor-reference.json',reference)
    for action in (native.export,native.native):
        with pytest.raises(ValueError,match='(evidence source changed|fixture changed|current independent tensor|Incomplete tensor patch)'):action()
