"""Full episode and extended component proofs retain their actual scope."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_cad_extended_status import detector,allrows
from . import web

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


@pytest.fixture
def extended(tmp_path):
    for name in ('cad-additional-v1','cplanemesh-v1'):
        original=BASE/name;folder=tmp_path/name;folder.mkdir()
        for filename in ('reference.json','audit.json','native.json','fixture-contract.json' if name=='cplanemesh-v1' else 'device-contract.json'):
            write_json(folder/filename,read_json(original/filename))
        r=read_json(folder/'reference.json');c=read_json(folder/('fixture-contract.json' if name=='cplanemesh-v1' else 'device-contract.json'))
        for filename in {*r['outputs_sha256'],*c['outputs_sha256'],'native-output.npz'}:(folder/filename).symlink_to(original/filename)
    return tmp_path


def test_actual_physical_extended_detectors_and_full_row_solver():
    a=detector(BASE/'cad-additional-v1');p=detector(BASE/'cplanemesh-v1',True);s=allrows(BASE)
    assert a['native_verified'] and a['native_cases']==18780 and a['pairs']==379 and len(a['groups'])==12
    assert a['maximum_error']<1e-14
    assert p['native_verified'] and p['native_cases']==3640 and p['maximum_error']==0
    assert s['cpu_verified'] and s['export_verified'] and s['native_verified'] and s['native_cases']==33
    assert s['constraint_rows']==s['observer_rows']==37521 and s['groups']==185 and s['previous_failed_state']=='failed'
    assert not any(v['connected_physics_verified'] or v['task_success'] for v in (a,p,s))


@pytest.mark.parametrize('plane',[False,True])
@pytest.mark.parametrize('change',['coverage','warning','address','contacts','raw','source','error','total'])
def test_extended_detector_credit_rejects_incomplete_or_changed_records(extended,plane,change):
    folder=extended/('cplanemesh-v1' if plane else 'cad-additional-v1');n=read_json(folder/'native.json')
    if change=='coverage':n['cases'].pop()
    if change=='warning':n['cases'][0]['stats'][3]=1
    if change=='address':n['cases'][0]['stats'][7]=1
    if change=='contacts':n['cases'][0]['contacts']=7
    if change=='raw':n['output_sha256']='changed'
    if change=='source':n['sources_sha256']={'/missing/source':'changed'}
    if change=='error':n['maximum_error']=1.
    if change=='total':n['transport_reads']+=1
    write_json(folder/'native.json',n);assert not detector(folder,plane)['native_verified']


@pytest.fixture
def solver(tmp_path):
    for name,files in [('allrows-solver-v1',['reference.json']),('allrows-solver-v2',['reference.json','contract.json']),
        ('allrows-solver-device-v1',['build.json','export.json','native.json'])]:
        folder=tmp_path/name;folder.mkdir()
        for filename in files:write_json(folder/filename,read_json(BASE/name/filename))
    r=read_json(tmp_path/'allrows-solver-v2/reference.json');n=read_json(tmp_path/'allrows-solver-device-v1/native.json')
    for filename in r['fixtures_sha256']:(tmp_path/'allrows-solver-v2'/filename).symlink_to(BASE/'allrows-solver-v2'/filename)
    for filename in n['outputs_sha256']:(tmp_path/'allrows-solver-device-v1'/filename).symlink_to(BASE/'allrows-solver-device-v1'/filename)
    e=read_json(tmp_path/'allrows-solver-device-v1/export.json')
    for name in e['graphs_sha256']:
        graph=tmp_path/'allrows-solver-device-v1'/name/'codegen/graph_0/main.py';graph.parent.mkdir(parents=True);graph.symlink_to(BASE/'allrows-solver-device-v1'/name/'codegen/graph_0/main.py')
    return tmp_path


@pytest.mark.parametrize('change',['case','force','source','velocity-bound','iterations','raw','compiler-settings'])
def test_all_row_solver_credit_requires_every_case_original_bounds_and_force_rows(solver,change):
    folder=solver/'allrows-solver-device-v1';n=read_json(folder/'native.json')
    if change=='case':n['cases'].pop()
    if change=='force':n['all_rows_force_expansion_exact']=False
    if change=='source':n['sources_sha256']={'/missing/source':'changed'}
    if change=='velocity-bound':n['cases'][0]['max_cpu_qacc_error']=1.
    if change=='iterations':n['cases'][0]['iterations']=51
    if change=='raw':n['outputs_sha256']['force-identity.npz']='changed'
    if change=='compiler-settings':
        r=read_json(solver/'allrows-solver-v2/reference.json');r['cpu_constraints_compiler_options']={};write_json(solver/'allrows-solver-v2/reference.json',r)
    write_json(folder/'native.json',n);assert not allrows(solver)['native_verified']


def test_actual_full_original_policy_episode_passes_numerics_but_not_task():
    from .mujoco_box_task_status import read_run
    folder=ROOT/'outputs/tt_isaac/source_nominal/decplm/rollouts/mujoco-policy-box-8bc17d02b0524731'
    r=read_run(folder);a=r['audit']
    assert r['source_current'] and r['execution_verified'] and not r['task_success_verified']
    assert a['controls']==750 and a['physics_steps']==3000 and a['counts']==dict(physics=0,policy=0,controller=0,broadphase=0)


def test_extended_and_solver_routes_expose_only_declared_json(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app);base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for stage,folder,name in [('plane-mesh','cplanemesh-v1','native.json'),('cad-additional','cad-additional-v1','native.json'),
        ('allrows','allrows-solver-v2','reference.json'),('allrows-device','allrows-solver-device-v1','native.json')]:
        write_json(base/folder/name,{'passed':False})
        assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==200
        for filename in ('native-output.npz','case-0-newton.npz','direct.so','fixture-bh.o'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{filename}').status_code==404
