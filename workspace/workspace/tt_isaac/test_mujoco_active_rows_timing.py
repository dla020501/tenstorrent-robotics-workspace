"""Paired original/packed performance retains numerical and execution gates."""
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_active_rows_timing_status import status
from . import web

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/active-rows-timing-v1'


def test_actual_paired_measurement_has_c_audit_and_keeps_cpu_speedup_false():
    s=status(BASE)
    assert s['source_current'] and s['measurement_verified'] and s['native_trials_passed']==12
    assert not s['cpu_speedup_verified'] and not s['physics_cpu_fallback'] and not s['task_success']
    cad=next(w for w in s['workloads'] if w['workload']=='actual-cad-g26')
    assert cad['npu_original_seconds_over_packed_seconds']>1 and cad['cpu_seconds_over_npu_seconds']<1


@pytest.mark.parametrize('change',['duration','summary','path','storage','cad-contact','audit'])
def test_paired_measurement_rejects_changed_durations_or_unexecuted_packed_path(tmp_path,change):
    c,cr,n,a=(read_json(BASE/name) for name in ('contract.json','cpu.json','native.json','audit.json'))
    names=set(c['files_sha256'])|{w['file'] for w in cr['workloads']}|{t['file'] for t in n['trials']}
    for name in names:(tmp_path/name).symlink_to(BASE/name)
    if change=='duration':n['trials'][7]['seconds']*=.1
    if change=='summary':a['workloads'][1]['cpu_seconds_over_npu_seconds']=100.
    if change=='path':n['trials'][7]['steps'][0]['newton_storage']='original'
    if change=='storage':n['trials'][7]['steps'][0]['newton_constraint_rows']=37521
    if change=='cad-contact':
        for row in n['trials'][7]['steps']:row['active_groups']=[g for g in row['active_groups'] if g!='g26']
    if change=='audit':a['trials'].pop()
    write_json(tmp_path/'contract.json',c);cr['contract_sha256']=digest(tmp_path/'contract.json');write_json(tmp_path/'cpu.json',cr)
    n['contract_sha256']=a['contract_sha256']=digest(tmp_path/'contract.json');n['cpu_sha256']=a['cpu_sha256']=digest(tmp_path/'cpu.json')
    write_json(tmp_path/'native.json',n);a['native_sha256']=digest(tmp_path/'native.json');write_json(tmp_path/'audit.json',a)
    assert not status(tmp_path)['measurement_verified']


def test_paired_timing_and_profile_worker_guards_are_exact(tmp_path,monkeypatch):
    from . import mujoco_active_rows_timing_status as timing
    from . import mujoco_active_rows_profile_status as profile
    modules=[];monkeypatch.setattr(timing,'live',lambda record,module:modules.append(module) or False)
    assert not timing.status(tmp_path)['live'];assert modules==['tt_isaac.mujoco_active_rows_bench']
    modules.clear();monkeypatch.setattr(profile,'live',lambda record,module:modules.append(module) or False)
    p=profile.status(tmp_path)
    assert not p['verified'] and not p['speedup_verified'] and not p['live']
    assert modules==['tt_isaac.mujoco_active_rows_profile']


def test_paired_timing_routes_expose_declared_json_only(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for stage,folder,names in [('active-connected','active-rows-connected-v1',('contract.json','native.json','audit.json')),
        ('active-timing','active-rows-timing-v1',('contract.json','cpu.json','native.json','audit.json','profile.json')),
        ('active-rows','active-rows-v1',('native-pack.json','audit-pack.json','native-newton-fixed.json','audit-newton-fixed.json'))]:
        for name in names:
            write_json(base/folder/name,{'passed':False});assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==200
        for name in ('newton-fixed-0.npz','pack-bh.o','main.py'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==404
