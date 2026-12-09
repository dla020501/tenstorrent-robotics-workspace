"""Full continuous accuracy requires every native step and independent C audit."""
import pytest
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_cad_connected_status import status

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/cad-connected-v6'


def test_actual_full_scene_accuracy_and_independent_c_without_task_or_speed_credit():
    s=status(BASE)
    assert s['source_current'] and s['connected_physics_verified'] and s['independent_c_audit_verified']
    assert s['passed_steps']==s['expected_steps']==dict(cases=26,own_state=64,continuations=256,forced_switches=16)
    assert not s['live'] and not s['physics_cpu_fallback'] and not s['speedup_verified'] and not s['task_success']
    native=read_json(BASE/'native.json')
    third=[r for r in native['continuations'] if r['seed']==2]
    assert len(third)==64 and third[-1]['index']==63 and third[-1]['errors']['qvel']<1e-3


@pytest.fixture
def proof(tmp_path):
    folder=tmp_path/'cad-connected-v6';folder.mkdir()
    c,n,a=(read_json(BASE/name) for name in ('contract.json','native.json','audit.json'))
    for name,value in [('contract.json',c),('native.json',n),('audit.json',a)]:write_json(folder/name,value)
    names=set(c['files_sha256'])
    for key in ('cases','own_state','continuations','forced_switches'):names.update(r['output_file'] for r in n[key])
    for name in names:(folder/name).symlink_to(BASE/name)
    return folder


@pytest.mark.parametrize('change',['continuation','raw','bounds','audit-rows','kinematics','acceleration'])
def test_full_accuracy_rejects_missing_steps_changed_bounds_or_missing_independent_checks(proof,change):
    c,n,a=(read_json(proof/name) for name in ('contract.json','native.json','audit.json'))
    if change=='continuation':n['continuations'].pop()
    if change=='raw':n['cases'][0]['output_sha256']='changed'
    if change=='bounds':c['qvel_absolute_bound']=1e-2
    if change=='audit-rows':a['rows'].pop()
    if change=='kinematics':a['original_c_kinematics_verified']=False
    if change=='acceleration':a['implicit_acceleration_continuity_verified']=False
    write_json(proof/'contract.json',c)
    n['contract_sha256']=a['contract_sha256']=digest(proof/'contract.json')
    write_json(proof/'native.json',n);a['native_sha256']=digest(proof/'native.json')
    write_json(proof/'audit.json',a)
    assert not status(proof)['connected_physics_verified']
