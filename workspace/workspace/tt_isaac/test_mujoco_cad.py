"""Capability gaps and CPU/build results cannot grant native/full-task credit."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_cad_status import status
from . import web


@pytest.fixture
def proof(tmp_path):
    original=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for name in ('cad-coverage-v1','cplanemesh-v1'):
        folder=base/name;folder.mkdir(parents=True);r=read_json(original/name/'reference.json')
        for file in r['outputs_sha256']:(folder/file).symlink_to(original/name/file)
        for file in ('reference.json','audit.json'):write_json(folder/file,read_json(original/name/file))
        if name=='cplanemesh-v1':
            c=read_json(original/name/'device-contract.json');write_json(folder/'device-contract.json',c)
            for file in c['outputs_sha256']:(folder/file).symlink_to(original/name/file)
    return tmp_path,base


def test_actual_all_pairs_three_contacts_and_capability_gap():
    r=status(ROOT/'outputs/tt_isaac');v=r['coverage'];p=r['plane_mesh']
    assert v['verified'] and v['physics_steps']==256 and v['trajectories']==4
    assert len(v['missing_solver_groups'])==15 and not v['current_native_capability_covers_continuations']
    assert {'g1','g4','g6','g81'}<=set(v['missing_solver_groups'])
    assert p['cpu_verified'] and p['cross_compile_verified'] and p['cases']==3640 and p['pairs']==46
    assert p['contact_capacity']==3 and p['slot_capacity']==4 and p['maximum_error']==0
    assert p['static_stack_bytes']==5520
    assert p['native_verified'] and p['device']['native_cases']==3640
    assert not p['connected_physics_verified'] and not r['full_task_verified']


@pytest.mark.parametrize('change',['states','pairs','missing','raw','source'])
def test_cpu_coverage_requires_complete_independent_audit_and_raw_closure(proof,change):
    root,base=proof;folder=base/'cad-coverage-v1';r=read_json(folder/'reference.json');a=read_json(folder/'audit.json')
    if change=='states':a['all_cpu_states_exact']=False
    if change=='pairs':a['original_pairs']=2401
    if change=='missing':a['missing_solver_groups']=[]
    if change=='raw':r['outputs_sha256']['continuations.npz']='changed'
    if change=='source':r['sources_sha256']={'/missing/source':'changed'}
    write_json(folder/'reference.json',r);a['reference_sha256']=digest(folder/'reference.json');write_json(folder/'audit.json',a)
    v=status(root)['coverage'];assert not v['verified'] and not v['current_native_capability_covers_continuations']


@pytest.mark.parametrize('change',['case','contact-count','capacity','packet','contact-coverage','raw','source','oracle'])
def test_plane_mesh_cpu_credit_requires_all_original_points_pairs_and_closed_sources(proof,change):
    root,base=proof;folder=base/'cplanemesh-v1';r=read_json(folder/'reference.json');a=read_json(folder/'audit.json')
    if change=='case':r['cases'].pop()
    if change=='contact-count':r['cases'][0]['contacts']=[4,4]
    if change=='capacity':r['original_contact_capacity']=1
    if change=='packet':a['packet_abi_replayed']=False
    if change=='contact-coverage':a['contact_counts']=[0,1]
    if change=='raw':r['outputs_sha256']['geometry.npz']='changed'
    if change=='source':r['sources_sha256']={'/missing/source':'changed'}
    if change=='oracle':r['oracle_sources_sha256']={'/missing/oracle':'changed'}
    write_json(folder/'reference.json',r);a['reference_sha256']=digest(folder/'reference.json');write_json(folder/'audit.json',a)
    p=status(root)['plane_mesh'];assert not p['cpu_verified'] and not p['cross_compile_verified'] and not p['native_verified']


@pytest.mark.parametrize('change',['stack','overlap','object','header','compiler'])
def test_plane_mesh_build_requires_bounded_stack_and_disjoint_three_contact_scratch(proof,change):
    root,base=proof;folder=base/'cplanemesh-v1';c=read_json(folder/'device-contract.json')
    if change=='stack':c['all_emitted_frame_sum_bytes']=7000
    if change=='overlap':c['transformation']['stats_offset']=196700
    if change=='object':c['outputs_sha256']['geometry-bh.o']='changed'
    if change=='header':c['header_dependencies_sha256']={'/missing/header':'changed'}
    if change=='compiler':c['compiler_sha256']='changed'
    write_json(folder/'device-contract.json',c);p=status(root)['plane_mesh']
    assert p['cpu_verified'] and not p['cross_compile_verified'] and not p['native_verified']


def test_capability_and_plane_artifacts_allow_only_declared_json(tmp_path,monkeypatch):
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive';monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    for stage,folder,names in [('cad-coverage','cad-coverage-v1',['reference.json','audit.json']),
        ('plane-mesh','cplanemesh-v1',['reference.json','audit.json','device-contract.json'])]:
        for name in names:
            write_json(base/folder/name,{'passed':False})
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==200
        for name in ('geometry.npz','continuations.npz','direct.so','geometry-bh.o'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==404
