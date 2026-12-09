"""Capacity growth must preserve force/body addresses across the whole scene."""
import copy
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from .mujoco_cbox_layout import expanded_layout
from .storage import ROOT,read_json,write_json
from . import web,mujoco_cbox_scene_status
from .decplm_parameter_world import digest


def original_schema():
    return read_json(ROOT/'outputs/tt_isaac/source_nominal/decplm/runtime/schema.json')


def test_every_original_contact_and_force_address_survives_capacity_growth():
    old=original_schema();new,indices,rows,extra,mapping=expanded_layout(old)
    assert len(indices)==12495 and len(rows)==37521 and len(extra)==4738
    assert len(mapping)==7757 and len(np.unique(mapping))==7757
    np.testing.assert_array_equal(indices[mapping],np.arange(7757))
    assert not np.intersect1d(extra,mapping).size
    # Real observation/sensor consumers can map nonzero forces from every old
    # row and all new rows; checking only zero initial arrays would miss errors.
    old_force=np.arange(23307,dtype='float32')+1
    old_rows=np.r_[np.arange(36),36+(mapping[:,None]*3+np.arange(3)).ravel()]
    expanded=old_force[rows]
    np.testing.assert_array_equal(expanded[old_rows],old_force)
    np.testing.assert_array_equal(rows[:36],np.arange(36))
    assert new['all_pair_count']==old['all_pair_count']==2402
    assert len(new['groups'])==185
    for before,after in zip(old['groups'],new['groups']):
        assert before['id']==after['id'] and before['pair_count']==after['pair_count']
        assert before['types']==after['types']
    assert old==original_schema()  # No mutation of the historical source schema.


def test_material_pair_replication_stays_inside_each_pair():
    old=original_schema();new,indices,_,_,_=expanded_layout(old)
    g=next(g for g in old['groups'] if g['id']=='g14');n=next(g for g in new['groups'] if g['id']=='g14')
    source=(indices[n['contact_start']:n['contact_stop']]-g['contact_start']).reshape(103,50)//4
    np.testing.assert_array_equal(source,np.broadcast_to(np.arange(103)[:,None],(103,50)))
    for name in ('contact.dist','contact.geom','contact.frame','efc_force','efc_J'):
        assert new['shapes'][str(new['names'][name])][0]==(37521 if name.startswith('efc_') else 12495)


@pytest.mark.parametrize('capacity',[4,8,9,49,51])
def test_capacity_cannot_silently_crop_the_pinned_detector(capacity):
    with pytest.raises(ValueError,match='full pinned C'):expanded_layout(original_schema(),capacity)


def test_scene_evidence_endpoint_has_an_explicit_download_allowlist(tmp_path,monkeypatch):
    folder=tmp_path/'source_nominal/decplm/mujoco-adaptive/cbox-scene-v1';folder.mkdir(parents=True)
    write_json(folder/'audit.json',{'passed':True});(folder/'actual-21.npz').write_bytes(b'raw')
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-cbox-scene/audit.json').status_code==200
    assert client.get('/api/decplm/mujoco-cbox-scene/actual-21.npz').status_code==404


def test_verified_ground_difference_is_visible_without_full_task_credit():
    value=mujoco_cbox_scene_status.status(ROOT/'outputs/tt_isaac')
    assert value['plane_cpu_verified'] and value['plane_native_verified'] and value['plane_pair_cases']==540
    assert value['box_only_connected_state']=='failed'
    assert not value['task_success']


def test_corrected_full_scene_partial_proof_remains_distinct_from_a_complete_run():
    value=mujoco_cbox_scene_status.status(ROOT/'outputs/tt_isaac')
    assert value['connected_source_current'] and value['connected_prefix_verified']
    assert value['connected_cases']==5 and value['connected_own_state_steps']==47
    assert value['connected_state']=='failed' and 'g29' in value['connected_error']
    assert not value['connected_physics_verified'] and not value['task_success']


def test_known_original_task_physics_failure_prevents_an_unchanged_relaunch(tmp_path,monkeypatch):
    from .mujoco_task_status import adapter
    from .mujoco_task_launch import launch
    from fastapi import HTTPException
    folder=tmp_path/'source_nominal/decplm/rollouts/failed-original';folder.mkdir(parents=True)
    source=tmp_path/'original.py';source.write_text('original source')
    write_json(folder/'task-contract.json',dict(backend='mujoco-ground-task-v1',inputs_sha256={str(source):digest(source)}))
    write_json(folder/'mujoco-task-audit.json',dict(passed=False,counts=dict(physics=48),contract_sha256=digest(folder/'task-contract.json')))
    performance=[dict(id='fullscene-ground-interleaved-01',source_current=True,methods=[dict(method='ground',measurement_verified=True)])]
    state=adapter(tmp_path,performance,dict(native_numeric_verified=True))
    assert not state['ready'] and state['known_physics_failures'][0]['failed_physics_steps']==48
    # This rejection occurs before any subprocess/device construction.
    with pytest.raises(HTTPException) as error:launch(object(),tmp_path,[])
    assert error.value.status_code==503


def test_ground_and_connected_downloads_reject_raw_arrays(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    for route,subdir in [('mujoco-cplane','cplane-v1'),('mujoco-cbox-connected','cbox-cplane-connected-v1')]:
        folder=tmp_path/'source_nominal/decplm/mujoco-adaptive'/subdir;folder.mkdir(parents=True)
        write_json(folder/'native.json',{'passed':False})
        assert client.get('/api/decplm/'+route+'/native.json').status_code==200
        assert client.get('/api/decplm/'+route+'/actual-0.npz').status_code==404


def test_current_direct_native_proof_does_not_grant_full_dynamics_credit():
    value=mujoco_cbox_scene_status.status(ROOT/'outputs/tt_isaac')
    assert value['device_geometry_to_contacts_verified'] and value['pair_cases_checked']==2266
    assert value['native_kinematics_cases']==5 and value['maximum_contacts']>=9
    assert not value['full_physics_integration_verified'] and not value['task_success']


def test_scalar_program_warms_persistent_output_copies_before_trace_capture(monkeypatch):
    from .mujoco_cbox_world import BoxProgram,Program
    program=object.__new__(BoxProgram);copies=[];values=[object(),object()];output=[object(),object(),object()]
    program.detector=lambda *args:output
    class FakeTT:
        @staticmethod
        def clone(x):return ('fixed-slot',x)
    program.ttnn=FakeTT();program.fixed_slots_ready=False
    monkeypatch.setattr(Program,'copy_into',lambda self,source,target:copies.append((source,target)))
    program.prepare_trace(values,object())
    assert program.fixed_slots_ready
    assert copies==list(zip(output,program.output_slots))


def test_uniform_native_model_precision_preserves_touching_boundary_without_bias():
    from .mujoco_cplane_world import native_model_metadata
    metadata=np.zeros((3,16),dtype='uint32');metadata[:,:2]=[[0,1],[0,29],[1,29]]
    authored=np.array([[.1,.2,.3,.2667,.1905,.35,0.]]*3,dtype='float64')
    metadata[:,2:]=authored.view('uint32')
    converted=native_model_metadata(metadata)
    np.testing.assert_array_equal(converted[:,:2],metadata[:,:2])
    np.testing.assert_array_equal(converted[:,2:].copy().view('float64'),authored.astype('float32').astype('float64'))
    # Native initial geometry stores0.35 in FP32. A separately unrounded
    # double extent invents a negative gap and enables four support rows.
    height=float(np.float32(.35));assert height-.35<0
    assert height-converted[:,2:].copy().view('float64')[0,5]==0
    np.testing.assert_array_equal(metadata[:,2:].copy().view('float64'),authored)


def test_expanded_world_rejects_changed_native_force_proof_before_physical_constructor(tmp_path,monkeypatch):
    from . import mujoco_cbox_world as world
    write_json(tmp_path/'export.json',{'passed':True})
    output=tmp_path/'force-expansion.npz';output.write_bytes(b'original native rows')
    source={'source':'sealed'};graphs={'constraints':'c','newton':'n','expand':'e'}
    write_json(tmp_path/'native.json',dict(passed=True,sources_sha256=source,export_sha256=digest(tmp_path/'export.json'),
        graphs_sha256=graphs,all_rows_force_expansion_exact=True,cases=[dict(case=i,passed=True) for i in range(3)],
        outputs_sha256={output.name:digest(output)}))
    monkeypatch.setattr(world,'checked_scene',lambda:None)
    monkeypatch.setattr(world,'checked_export',lambda:{'graphs_sha256':graphs})
    monkeypatch.setattr(world,'solver_directory',lambda:tmp_path)
    monkeypatch.setattr(world,'sources',lambda:source)
    opened=[];monkeypatch.setattr(world.MujocoPhaseWorld,'__init__',lambda *a,**k:opened.append(True))
    output.write_bytes(b'changed native rows')
    with pytest.raises(ValueError,match='native solver output changed'):world.MujocoCBoxWorld()
    assert not opened


@pytest.mark.parametrize('mutation',['raw','audit-case','contract'])
def test_changed_scene_outputs_revoke_contact_credit(tmp_path,mutation):
    source=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/cbox-scene-v1'
    folder=tmp_path/'source_nominal/decplm/mujoco-adaptive/cbox-scene-v1';folder.mkdir(parents=True)
    c=read_json(source/'contract.json');n=read_json(source/'native.json');a=read_json(source/'audit.json')
    # Preserve declared input/source closure; only paths to copied raw outputs
    # change. This verifies the reader without a device or NumPy recomputation.
    for name,sha in c['files_sha256'].items():(folder/name).write_bytes((source/name).read_bytes())
    write_json(folder/'contract.json',c)
    for r in n['cases']:(folder/r['output_file']).write_bytes((source/r['output_file']).read_bytes())
    if mutation=='raw':(folder/n['cases'][0]['output_file']).write_bytes(b'changed')
    elif mutation=='audit-case':a['cases'].pop()
    elif mutation=='contract':n['contract_sha256']='stale'
    write_json(folder/'native.json',n);a['native_sha256']=digest(folder/'native.json');write_json(folder/'audit.json',a)
    assert not mujoco_cbox_scene_status.status(tmp_path)['device_geometry_to_contacts_verified']
