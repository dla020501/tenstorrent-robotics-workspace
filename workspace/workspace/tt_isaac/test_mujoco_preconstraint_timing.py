"""Paired original/packed performance retains numerical and execution gates."""
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_preconstraint_timing_status import status
from . import web

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/preconstraint-timing-v1'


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

