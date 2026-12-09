"""Exact collision-only evidence must not turn into full simulator credit."""
import pytest
from fastapi.testclient import TestClient

from . import mujoco_cbox_status as status,mujoco_cbox_device as device,web
from .storage import write_json,read_json
from .decplm_parameter_world import digest


@pytest.fixture
def evidence(tmp_path,monkeypatch):
    d=tmp_path/'cbox-port-v1';d.mkdir();source=tmp_path/'cbox.cpp';source.write_text('complete C face and edge equations')
    for name in ['all-cases.npz','workspace-actual.npz','workspace-double.so','workspace-bh.elf','workspace-bh.su','native-output.npz']:
        (d/name).write_bytes(b'sealed fixture')
    r=dict(passed=True,cases=[dict(variants=dict(double=dict(passed=True))) for _ in range(2073)],
        stats=dict(double=dict(failed=0,max_contacts=9),float=dict(failed=5)),sources_sha256={str(source):digest(source)},
        recorded_sources_sha256={},output_sha256=digest(d/'all-cases.npz'))
    write_json(d/'reference.json',r)
    c=dict(passed=True,cases=2073,capacity=50,workspace_bytes=8992,sources_sha256={str(source):digest(source)},
        cpu_reference_sha256=digest(d/'reference.json'),expected_sha256=digest(d/'all-cases.npz'),
        workspace_output_sha256=digest(d/'workspace-actual.npz'),library_sha256=digest(d/'workspace-double.so'),
        cross_compile=dict(passed=True,elf_sha256=digest(d/'workspace-bh.elf'),stack_sha256=digest(d/'workspace-bh.su')))
    write_json(d/'device-contract.json',c)
    n=dict(passed=True,native_verified=True,pid=0,contract_sha256=digest(d/'device-contract.json'),sources_sha256=c['sources_sha256'],cores=120,
        output_sha256=digest(d/'native-output.npz'),cases=[dict(case=i,passed=True,contacts=9 if i==0 else 0,expected_contacts=9 if i==0 else 0,max_error=0.) for i in range(2073)])
    write_json(d/'native.json',n)
    monkeypatch.setattr(device,'directory',lambda:d);monkeypatch.setattr(device,'sources',lambda:{str(source):digest(source)})
    monkeypatch.setattr(web,'DATA',tmp_path)
    return tmp_path,d,source


def test_fp32_failure_is_visible_but_does_not_erase_exact_scalar_result(evidence):
    root,_,_=evidence;r=status.status(root)
    assert r['cpu_verified'] and r['native_verified'] and r['cross_compile_verified']
    assert r['fp32_failed_cases']==5 and r['largest_observed_contacts']==9 and r['capacity']==50
    assert not r['full_physics_integration_verified'] and not r['task_success']


@pytest.mark.parametrize('changed',['source','cpu-output','workspace-output','risc-object','native-output','native-case','native-contract'])
def test_stale_or_incomplete_exact_detector_proof_loses_native_credit(evidence,changed):
    root,d,source=evidence
    if changed in ['native-case','native-contract']:
        r=read_json(d/'native.json')
        if changed=='native-case':r['cases'].pop()
        else:r['contract_sha256']='stale'
        write_json(d/'native.json',r)
    else:
        target={'source':source,'cpu-output':d/'all-cases.npz','workspace-output':d/'workspace-actual.npz',
            'risc-object':d/'workspace-bh.elf','native-output':d/'native-output.npz'}[changed]
        target.write_bytes(b'changed')
    assert not status.status(root)['native_verified']


def test_changed_reference_stops_before_native_device_import(evidence):
    _,d,source=evidence;source.write_text('changed')
    with pytest.raises(ValueError,match='source changed'):device.native()


def test_cbox_downloads_only_explicit_json_proofs(evidence):
    client=TestClient(web.app)
    assert client.get('/api/decplm/mujoco-cbox/native.json').status_code==200
    assert client.get('/api/decplm/mujoco-cbox/native-output.npz').status_code==404
    assert client.get('/api/decplm/mujoco-cbox/workspace-bh.elf').status_code==404
