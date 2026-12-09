"""Expanded contact projection must preserve every selected physical/force row."""
from copy import deepcopy
import numpy as np
import pytest

from .storage import ROOT,read_json
from .mujoco_nativeccd_ground_bridge import layout,project,extend,select


@pytest.fixture
def schemas():
    root=ROOT/'outputs/tt_isaac/source_nominal/decplm'
    return (read_json(root/'runtime/schema.json'),read_json(root/'mujoco-adaptive/cbox-scene-v1/schema-expanded.json'),
        read_json(root/'mujoco-adaptive/g0-g5-v1/contract.json'))


def test_original_contact_addresses_material_identity_and_force_extents(schemas):
    old,new,c=schemas;info=layout(old,new,c)
    assert info['full_contact_slots']==12495 and info['full_constraint_rows']==37521
    assert info['constraint_rows']==246 and len(info['rows'])==246 and max(info['rows'])==557
    assert info['indices']==list(range(60))+list(range(164,174))
    sentinel=np.arange(246,dtype='float32')+1;force=np.zeros(23307,dtype='float32');force[info['rows']]=sentinel
    actual=extend(force,info)
    assert actual.shape==(37521,)
    np.testing.assert_array_equal(actual[info['rows']],sentinel)
    assert np.count_nonzero(actual)==246
    force[1000]=1
    with pytest.raises(ValueError,match='unselected force'):extend(force,info)


@pytest.mark.parametrize('change',['ground-shift','foot-count','leaf','observer','limits','groups'])
def test_shape_or_address_changes_require_new_proof(schemas,change):
    old,new,c=deepcopy(schemas)
    if change=='ground-shift':new['groups'][0]['contact_start']=1
    if change=='foot-count':next(g for g in new['groups'] if g['id']=='g5')['contact_stop']+=1
    if change=='leaf':new['names']['contact.dist']=new['names']['contact.pos']
    if change=='observer':new['shapes'][str(new['names']['efc_force'])][0]-=3
    if change=='limits':c['limit_rows']=35
    if change=='groups':c['groups']=['g0']
    with pytest.raises(ValueError):layout(old,new,c)


def test_projection_retains_full_prefix_and_never_alters_physical_inputs(schemas):
    info=layout(*schemas);values=[]
    for leaf in info['input_leaves']:
        shape=(12495,3) if leaf in info['dynamic_leaves'] else (54,3)
        values.append(np.arange(np.prod(shape),dtype='float32').reshape(shape))
    output=project(values,info)
    for leaf,old,new in zip(info['input_leaves'],values,output):
        if leaf in info['dynamic_leaves']:
            assert new.shape==(7757,3);np.testing.assert_array_equal(new,old[:7757])
        else:assert new is old
    values[info['input_leaves'].index(info['dynamic_leaves'][0])]=np.zeros((174,3))
    with pytest.raises(ValueError,match='full expanded contact'):project(values,info)


@pytest.mark.parametrize('active,forced,expected',[([],False,'ground'),(['g0'],False,'ground'),(['g0','g5'],False,'ground'),
    (['g5','g14'],False,'full'),(['g29'],False,'full'),(['unsupported'],False,'full'),(['g0'],True,'full')])
def test_other_active_groups_and_forced_checks_keep_full_solver(active,forced,expected):
    assert select(active,forced)==expected


def test_actual_component_proof_retains_full_observers_without_switching_or_speedup_credit():
    from .mujoco_nativeccd_ground_status import status
    value=status(ROOT/'outputs/tt_isaac')
    assert value['cpu_verified'] and value['cpu_cases']==8
    assert value['full_observer_rows']==37521
    assert value['native_verified'] and value['native_cases']==8
    assert value['connected_switching_verified'] and value['forced_switches']==16
    assert value['connected']['cases']==14 and value['connected']['passed_own_state_steps']==64
    assert not value['speedup_verified'] and not value['task_success']


def test_missing_forced_record_revokes_switching_credit(monkeypatch):
    from . import mujoco_nativeccd_ground_status as reader
    original=reader.read_json
    def changed(path,default=None):
        value=original(path,default)
        if str(path).endswith('nativeccd-ground-connected-v1/native.json'):
            value={**value,'forced_switches':value['forced_switches'][:-1]}
        return value
    monkeypatch.setattr(reader,'read_json',changed)
    value=reader.status(ROOT/'outputs/tt_isaac')
    assert value['native_verified'] and value['connected']['verified'] and not value['connected_switching_verified']


def test_changed_forced_output_revokes_switching_credit(monkeypatch):
    from . import mujoco_nativeccd_ground_status as reader
    original=reader.digest
    monkeypatch.setattr(reader,'digest',lambda path:'changed' if str(path).endswith('forced-switch-003.npz') else original(path))
    value=reader.status(ROOT/'outputs/tt_isaac')
    assert value['native_verified'] and value['connected']['verified'] and not value['connected_switching_verified']
