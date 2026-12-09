"""Current full-scene timing must retain the independent accuracy gate."""
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
import pytest
from .mujoco_cad_timing_status import status
from . import web

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/cad-timing-v1'


def test_actual_matched_timing_is_gated_on_v6_accuracy_and_identical_cpu_scene():
    s=status(BASE);c=read_json(BASE/'contract.json')
    assert s['source_current'] and s['cpu_verified'] and c['verified_world']=='cad-connected-v6' and c['verified_physics_steps']==362
    assert c['batch_size']==1 and c['steps_per_trial']==32 and c['warmup_steps']==4
    assert [w['workload'] for w in s['cpu_workloads']]==['initial-ground','actual-cad-g26']
    assert all(w['timing']['median_step_seconds']>0 for w in s['cpu_workloads'])
    assert not s['task_success'] and not s['physics_cpu_fallback']


def test_missing_independent_timing_audit_cannot_grant_measurement_or_speed_credit(tmp_path):
    s=status(tmp_path)
    assert not s['measurement_verified'] and not s['cpu_speedup_verified'] and not s['cpu_verified']
    assert s['expected_trials']==12 and s['batch_size']==1


def test_current_timing_guard_matches_the_exact_worker_module(tmp_path,monkeypatch):
    from . import mujoco_cad_timing_status as reader
    modules=[];monkeypatch.setattr(reader,'live',lambda record,module:modules.append(module) or False)
    assert not reader.status(tmp_path)['live']
    assert modules==['tt_isaac.mujoco_cad_bench']


def test_timing_route_exposes_json_and_rejects_native_raw_files(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    p=tmp_path/'source_nominal/decplm/mujoco-adaptive/cad-timing-v1'
    for name in ('contract.json','cpu.json','native.json','audit.json'):
        write_json(p/name,{'passed':False});assert client.get('/api/decplm/mujoco-mesh/reference/cad-v6-timing/'+name).status_code==200
    for name in ('actual-cad-g26-0-full.npz','main.py','portable.so'):
        assert client.get('/api/decplm/mujoco-mesh/reference/cad-v6-timing/'+name).status_code==404


def test_actual_12_trial_measurement_has_independent_c_audit_and_no_cpu_speedup():
    s=status(BASE)
    assert s['measurement_verified'] and s['native_trials_passed']==12
    assert len(s['workloads'])==2 and not s['cpu_speedup_verified']
    assert all(w['cpu_seconds_over_npu_seconds']<1 for w in s['workloads'])


@pytest.mark.parametrize('change',['duration','cpu-duration','mode','storage','cad-contact','raw','audit','summary'])
def test_measurement_rejects_modified_durations_paths_or_incomplete_audit(tmp_path,change):
    c,cr,n,a=(read_json(BASE/name) for name in ('contract.json','cpu.json','native.json','audit.json'))
    names=set(c['files_sha256'])|{r['file'] for r in cr['workloads']}|{r['file'] for r in n['trials']}
    for name in names:(tmp_path/name).symlink_to(BASE/name)
    if change=='duration':n['trials'][0]['seconds']*=2
    if change=='cpu-duration':cr['workloads'][0]['timing']['trial_seconds'][0]*=2
    if change=='mode':n['trials'][0]['mode']='adaptive'
    if change=='storage':n['trials'][0]['steps'][0]['constraint_rows']=246
    if change=='cad-contact':
        for row in n['trials'][6]['steps']:row['active_groups']=[g for g in row['active_groups'] if g!='g26']
    if change=='raw':n['trials'][0]['output_sha256']='changed'
    if change=='audit':a['trials'].pop()
    if change=='summary':a['workloads'][0]['cpu_seconds_over_npu_seconds']=100.
    write_json(tmp_path/'contract.json',c);cr['contract_sha256']=digest(tmp_path/'contract.json');write_json(tmp_path/'cpu.json',cr)
    n['contract_sha256']=a['contract_sha256']=digest(tmp_path/'contract.json');n['cpu_sha256']=a['cpu_sha256']=digest(tmp_path/'cpu.json')
    write_json(tmp_path/'native.json',n);a['native_sha256']=digest(tmp_path/'native.json');write_json(tmp_path/'audit.json',a)
    assert not status(tmp_path)['measurement_verified']
