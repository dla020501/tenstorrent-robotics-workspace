"""Benchmark provenance and live owners must remain independent of green flags."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from . import mujoco_performance as bench,mujoco_performance_status as status,web
from .storage import write_json,read_json
from .decplm_parameter_world import digest


@pytest.fixture
def evidence(tmp_path,monkeypatch):
    folder=tmp_path/'source_nominal/decplm/mujoco-performance/fullscene-test';folder.mkdir(parents=True)
    source=tmp_path/'physics.py';source.write_bytes(b'original full-scene engine')
    c=dict(id='fullscene-test',trials=3,inputs_sha256={str(source):digest(source)})
    write_json(folder/'contract.json',c)
    np.savez(folder/'cpu-final.npz',qpos=np.zeros(57),qvel=np.zeros(54))
    write_json(folder/'cpu.json',dict(passed=True,contract_sha256=digest(folder/'contract.json'),
        outputs_sha256=digest(folder/'cpu-final.npz')))
    records=[]
    for i in range(3):
        file=folder/f'program-traces-trial-{i}.npz';np.savez(file,qpos=np.zeros(57),qvel=np.zeros(54))
        records.append(dict(trial=i,file=file.name,output_sha256=digest(file)))
    write_json(folder/'program-traces.json',dict(method='program-traces',state='checked',passed=True,
        numerical_agreement_verified=True,contract_sha256=digest(folder/'contract.json'),trials=records,
        cpu_seconds_over_npu_seconds=.1,pid=0))
    monkeypatch.setattr(bench,'DATA',tmp_path/'source_nominal')
    monkeypatch.setattr(web,'DATA',tmp_path)
    return tmp_path,folder,source


@pytest.mark.parametrize('changed',['source','cpu-output','native-output','contract'])
def test_changed_evidence_cannot_claim_measurement_or_speedup(evidence,changed):
    root,folder,source=evidence
    target={'source':source,'cpu-output':folder/'cpu-final.npz',
        'native-output':folder/'program-traces-trial-2.npz','contract':folder/'contract.json'}[changed]
    if changed=='contract':
        c=read_json(target);c['trials']=1;write_json(target,c)
    else:target.write_bytes(b'changed')
    e=status.experiments(root)[0]
    assert not e['speedup_verified']
    assert not e['methods'][0]['measurement_verified']
    if changed=='cpu-output':assert not e['cpu_measurement_verified']


def test_correct_but_slower_npu_never_counts_as_speedup(evidence):
    root,_,_=evidence;e=status.experiments(root)[0]
    assert e['cpu_measurement_verified'] and e['methods'][0]['measurement_verified']
    assert not e['speedup_verified'] and not e['task_success']


def test_source_change_rejected_before_native_constructor(evidence,monkeypatch):
    from . import mujoco_phase_world as world
    _,_,source=evidence;source.write_bytes(b'changed')
    def forbidden(*args):raise AssertionError('Changed benchmark reached hardware constructor')
    monkeypatch.setattr(world,'MujocoPhaseWorld',forbidden)
    with pytest.raises(ValueError,match='source/model changed'):bench.native('fullscene-test','program-traces')


def test_live_benchmark_reserves_web_launch(evidence,monkeypatch):
    from . import decplm_jobs
    root,folder,_=evidence
    report=read_json(folder/'program-traces.json');report.update(state='running',pid=123)
    write_json(folder/'program-traces.json',report)
    monkeypatch.setattr(status,'process_live',lambda pid,identifier,method:pid==123)
    assert decplm_jobs.read_parameter_validation_owners(root)[0]['live']
    client=TestClient(web.app)
    response=client.post('/api/decplm/rollouts',json={})
    assert response.status_code==409


def test_artifact_routes_reject_unknown_files(evidence):
    _,_,_=evidence;client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-performance/fullscene-test/cpu.json').status_code==200
    assert client.get('/api/decplm/mujoco-performance/fullscene-test/cpu-final.npz').status_code==404
    assert client.get('/api/decplm/mujoco-performance/fullscene-test/not-a-file').status_code==404


def test_adaptive_timing_without_transition_evidence_cannot_pass(evidence):
    root,folder,_=evidence
    r=read_json(folder/'program-traces.json')
    r.update(method='adaptive',cpu_seconds_over_npu_seconds=2.,
        actual_natural_storage_transition_verified=True,forced_switch_state_preservation_verified=True,
        validation=[])
    write_json(folder/'adaptive.json',r)
    e=status.experiments(root)[0];adaptive=next(m for m in e['methods'] if m['method']=='adaptive')
    assert not adaptive['measurement_verified'] and not e['speedup_verified']


def test_variant_download_does_not_expose_inputs(evidence):
    root,_,_=evidence;directory=root/'source_nominal/decplm/mujoco-adaptive/g0-v1'
    write_json(directory/'reference.json',dict(passed=True,contact_slots=60))
    client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-variant/reference.json').status_code==200
    assert client.get('/api/decplm/mujoco-variant/metadata.npz').status_code==404


@pytest.mark.parametrize('changed',[None,'profiler-source','raw-state','contract','missing-storage','missing-step'])
def test_adaptive_profile_requires_current_full_trajectory_evidence(evidence,changed):
    root,folder,_=evidence
    source=folder/'profiler.py';source.write_text('isolated diagnostic source')
    output=folder/'profile-final.npz';np.savez(output,qpos=np.zeros((32,57)))
    report=dict(state='checked',passed=True,pid=0,profiler_kind='adaptive',
        numerical_agreement_verified=True,both_storage_paths_verified=True,
        contract_sha256=digest(folder/'contract.json'),output_sha256=digest(output),
        inputs_sha256={str(source):digest(source)},step_measurements=[{} for _ in range(32)],
        by_storage=dict(g0={},full={}))
    if changed=='profiler-source':source.write_text('changed diagnostic source')
    if changed=='raw-state':output.write_bytes(b'changed actual states')
    if changed=='contract':report['contract_sha256']='wrong'
    if changed=='missing-storage':report['by_storage'].pop('full')
    if changed=='missing-step':report['step_measurements'].pop()
    write_json(folder/'profile.json',report)
    e=status.experiments(root)[0]
    assert e['profile']['measurement_verified']==(changed is None)
    assert e['methods'][0]['measurement_verified'] and not e['speedup_verified']


def test_live_adaptive_profiler_reserves_launch_without_numeric_credit(evidence,monkeypatch):
    root,folder,_=evidence
    write_json(folder/'profile.json',dict(state='initializing',passed=False,pid=123,profiler_kind='adaptive'))
    monkeypatch.setattr(status,'process_live',lambda pid,identifier,method:pid==123 and method=='adaptive-profile')
    e=status.experiments(root)[0]
    assert e['live'] and e['profile']['live'] and not e['profile']['measurement_verified']
    assert any(o['pid']==123 for o in status.owners(root))
    assert TestClient(web.app).post('/api/decplm/rollouts',json={}).status_code==409


def test_dense_timing_requires_all_pair_audit_in_both_actual_trajectories(evidence):
    root,folder,_=evidence
    c=read_json(folder/'contract.json');c['broadphase_variant']='dense-v1';write_json(folder/'contract.json',c)
    sha=digest(folder/'contract.json')
    cpu=read_json(folder/'cpu.json');cpu['contract_sha256']=sha;write_json(folder/'cpu.json',cpu)
    r=read_json(folder/'program-traces.json');r.update(method='adaptive',contract_sha256=sha,
        actual_natural_storage_transition_verified=True,forced_switch_state_preservation_verified=True,validation=[])
    for experiment,name,key in [('fullscene-mujoco-01','program-traces.json','baseline_report_sha256'),
            ('fullscene-adaptive-01','adaptive.json','adaptive_baseline_report_sha256')]:
        file=folder.parent/experiment/name;write_json(file,dict(passed=True))
        r[key]=digest(file)
    for name,length in [('natural',32),('forced-switch',8)]:
        file=folder/f'{name}-validation.npz';np.savez(file,qpos=np.zeros((length,57)))
        r['validation'].append(dict(name=name,passed=True,steps=[{} for _ in range(length)],
            file=file.name,output_sha256=digest(file)))
    write_json(folder/'adaptive.json',r)
    def verified():return next(m for m in status.experiments(root)[0]['methods'] if m['method']=='adaptive')['measurement_verified']
    assert not verified()
    for v in r['validation']:
        v['all_original_broadphase_flags_exact']=True
        for step in v['steps']:step['all_original_broadphase_flags_exact']=True
    write_json(folder/'adaptive.json',r);assert verified()
    r['validation'][0]['steps'][23]['all_original_broadphase_flags_exact']=False
    write_json(folder/'adaptive.json',r);assert not verified()


@pytest.mark.parametrize('broken',[None,'missing-baseline','duplicate-order','unloaded-timing','missing-full-fallback','missing-pair-audit','raw-baseline'])
def test_interleaved_ground_measurement_requires_loaded_contacts_and_every_path(evidence,broken):
    root,folder,_=evidence
    order=['baseline','optimized','optimized','baseline','baseline','optimized']
    c=read_json(folder/'contract.json');c.update(kind='ground-contact-interleaved',broadphase_variant='dense-v1',order=order)
    write_json(folder/'contract.json',c);sha=digest(folder/'contract.json')
    cpu=read_json(folder/'cpu.json');cpu['contract_sha256']=sha;write_json(folder/'cpu.json',cpu)
    r=dict(method='ground',state='checked',passed=True,pid=0,contract_sha256=sha,numerical_agreement_verified=True,
        actual_ground_contact_timing_verified=True,actual_natural_storage_transition_verified=True,
        forced_switch_state_preservation_verified=True,order=order,trials=[],baseline_trials=[],validation=[])
    for sequence,method in enumerate(order):
        file=folder/f'ground-{sequence}.npz';np.savez(file,qpos=np.zeros(57))
        tier='g0-g5' if method=='optimized' else 'full'
        trial=dict(sequence=sequence,variant=method,file=file.name,output_sha256=digest(file),storage_counts={tier:13},
            steps=[dict(active_groups=['g0','g5'],contact_storage=tier) for _ in range(32)])
        r['trials' if method=='optimized' else 'baseline_trials'].append(trial)
    for name,tiers in [('natural',['g0','g0-g5']),('forced-switch',['g0','g0-g5','full'])]:
        file=folder/f'{name}.npz';np.savez(file,state=np.zeros((32,112)))
        steps=[dict(contact_storage=tiers[i%len(tiers)],active_groups=['g0','g5'],all_original_broadphase_flags_exact=True) for i in range(32)]
        r['validation'].append(dict(name=name,passed=True,steps=steps,file=file.name,
            output_sha256=digest(file),all_original_broadphase_flags_exact=True))
    if broken=='missing-baseline':r['baseline_trials'].pop()
    if broken=='duplicate-order':r['trials'][0]['sequence']=0
    if broken=='unloaded-timing':
        for step in r['trials'][0]['steps']:step['active_groups']=['g0']
    if broken=='missing-full-fallback':
        for step in r['validation'][1]['steps']:step['contact_storage']='g0-g5'
    if broken=='missing-pair-audit':r['validation'][0]['steps'][23]['all_original_broadphase_flags_exact']=False
    if broken=='raw-baseline':(folder/r['baseline_trials'][1]['file']).write_bytes(b'changed native baseline')
    write_json(folder/'ground.json',r)
    actual=next(m for m in status.experiments(root)[0]['methods'] if m['method']=='ground')
    assert actual['measurement_verified']==(broken is None)
