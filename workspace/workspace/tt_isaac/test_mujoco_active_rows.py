"""Exact zero tests, original row addresses, and mandatory overflow fallback."""
import numpy as np
import pytest
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_active_rows_reference import pack,expand,contact_indices,LIMITS,ROWS,CAPACITY


def inputs():
    p=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/allrows-solver-v2/case-0-newton-inputs.npz'
    with np.load(p) as a:values=[a[str(i)].copy() for i in range(8)]
    values[5][LIMITS:]=0.;values[7][LIMITS:]=0.
    return values


def test_nonzero_impedance_alone_does_not_create_a_contact_force():
    v=inputs();assert np.all(v[6][LIMITS:]!=0)
    packed,ids=pack(v)
    assert len(ids)==0 and not np.any(packed[5][LIMITS:]) and not np.any(packed[7][LIMITS:])
    np.testing.assert_array_equal(packed[5][:LIMITS],v[5][:LIMITS])
    np.testing.assert_array_equal(packed[6][:LIMITS],v[6][:LIMITS])


def test_smallest_float32_jacobian_and_nonzero_target_are_both_retained():
    v=inputs();v[5][LIMITS+9,0]=np.nextafter(np.float32(0),np.float32(1));v[7][LIMITS+30]=1.
    packed,ids=pack(v)
    np.testing.assert_array_equal(ids,[3,10])
    assert packed[5][LIMITS,0].view('uint32')==1 and packed[7][LIMITS+3]==1.


def test_force_scatter_keeps_zero_jacobian_nonzero_target_observation():
    v=inputs();v[7][LIMITS+300]=1.;packed,ids=pack(v)
    force=np.zeros(ROWS,dtype='float32');force[LIMITS:LIMITS+3]=[2.,3.,4.]
    actual=expand(force,ids)
    np.testing.assert_array_equal(actual[LIMITS+300:LIMITS+303],[2.,3.,4.])
    assert np.count_nonzero(actual)==3


def test_overflow_rejects_compact_execution_without_truncating_full_arrays():
    v=inputs();v[5][LIMITS+np.arange(CAPACITY+1)*3,0]=1.;before=v[5].copy()
    packed,ids=pack(v)
    assert packed is None and len(ids)==CAPACITY+1
    np.testing.assert_array_equal(v[5],before)


def test_signed_zero_is_zero_and_sparse_mapping_keeps_original_order():
    v=inputs();v[5][LIMITS,0]=-0.;v[7][LIMITS+3]=-0.
    v[5][LIMITS+3*100,2]=1.;v[5][LIMITS+3*4,2]=1.
    np.testing.assert_array_equal(contact_indices(v[5],v[7]),[4,100])
    _,ids=pack(v);sentinel=np.arange(ROWS,dtype='float32')+1;actual=expand(sentinel,ids)
    np.testing.assert_array_equal(actual[:LIMITS],sentinel[:LIMITS])
    np.testing.assert_array_equal(actual[LIMITS+12:LIMITS+15],sentinel[LIMITS:LIMITS+3])
    np.testing.assert_array_equal(actual[LIMITS+300:LIMITS+303],sentinel[LIMITS+3:LIMITS+6])


def test_actual_33_case_cpu_proof_does_not_grant_native_or_speed_credit():
    p=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/active-rows-v1/reference.json';r=read_json(p)
    assert r['passed'] and len(r['cases'])==33 and max(c['contacts'] for c in r['cases'])==14
    assert r['compact_rows']==228 and r['original_rows']==37521 and r['overflow_requires_full_npu']
    assert not r['native_verified'] and not r['connected_physics_verified'] and not r['speedup_verified'] and not r['task_success']


def test_actual_37_native_mapping_and_fallback_cases_have_independent_audit():
    from .mujoco_active_rows_status import status
    s=status(ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/active-rows-v1')
    assert s['cpu_verified'] and s['compiled'] and s['pack_native_verified'] and s['pack_cases']==37
    assert s['overflow_full_npu_required'] and not s['connected_physics_verified'] and not s['speedup_verified']


def test_actual_tracked_persistent_slot_newton_has_independent_full_row_audit():
    from .mujoco_active_rows_status import status
    s=status(ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/active-rows-v1')
    assert s['newton_native_verified'] and s['newton_native_cases']==33
    assert not s['connected_physics_verified'] and not s['speedup_verified'] and not s['physics_cpu_fallback']
    assert s['previous_newton_error']


@pytest.fixture
def proof(tmp_path):
    base=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/active-rows-v1'
    folder=tmp_path/'active-rows-v1';folder.mkdir()
    (tmp_path/'allrows-solver-v2').symlink_to(base.parent/'allrows-solver-v2',target_is_directory=True)
    names=('reference.json','device-contract.json','native-pack.json','audit-pack.json','export.json','native-newton-fixed.json','audit-newton-fixed.json')
    for name in names:write_json(folder/name,read_json(base/name))
    r,d,n,nn=(read_json(base/name) for name in ('reference.json','device-contract.json','native-pack.json','native-newton-fixed.json'))
    files=set(r['outputs_sha256'])|{x['file'] for x in n['cases']}|{x['file'] for x in nn['cases']}
    files.update(name for k in d['kernels'].values() for name in k['outputs_sha256'])
    for name in files:(folder/name).symlink_to(base/name)
    (folder/'newton').symlink_to(base/'newton',target_is_directory=True)
    return folder


@pytest.mark.parametrize('change',['case','tracking','persistent','row-addresses','raw','export'])
def test_native_newton_credit_requires_all_inputs_safe_buffers_and_row_audit(proof,change):
    from .mujoco_active_rows_status import status
    n,a,e=(read_json(proof/name) for name in ('native-newton-fixed.json','audit-newton-fixed.json','export.json'))
    if change=='case':n['cases'].pop()
    if change=='tracking':n['trace_allocation_tracking']=False
    if change=='persistent':n['persistent_public_pack_slots']=False
    if change=='row-addresses':a['original_force_addresses_verified']=False
    if change=='raw':n['cases'][0]['output_sha256']=a['cases'][0]['output_sha256']='changed'
    if change=='export':e['graph_sha256']='changed'
    write_json(proof/'export.json',e);n['export_sha256']=a['export_sha256']=digest(proof/'export.json')
    n['pack_sha256']=digest(proof/'native-pack.json')
    write_json(proof/'native-newton-fixed.json',n);a['native_sha256']=digest(proof/'native-newton-fixed.json')
    a['pack_audit_sha256']=digest(proof/'audit-pack.json');write_json(proof/'audit-newton-fixed.json',a)
    assert not status(proof)['newton_native_verified']


def test_overflow_dispatches_the_unchanged_full_npu_inputs(monkeypatch):
    # Pair the actual65-contact device witness with the world dispatch guard.
    from types import SimpleNamespace
    from .mujoco_active_rows_world import MujocoActiveRowsWorld,PreviousWorld
    world=MujocoActiveRowsWorld.__new__(MujocoActiveRowsWorld)
    world.force_original_newton=False;world.program_calls=0;world.active_fallbacks=0
    world.active_packer=SimpleNamespace(pack=lambda *x:None,fallback_flag=lambda:1)
    world.utils=SimpleNamespace(get_scalar_from_tensor=lambda x:x)
    values=inputs();called=[]
    monkeypatch.setattr(PreviousWorld,'solve_standard',lambda self,*args:called.append(args) or 9)
    assert world.solve_standard(values[4],values[5],values[6],values[7])==9
    assert world.active_fallbacks==1 and len(called)==1
    assert all(a is b for a,b in zip(called[0],(values[4],values[5],values[6],values[7]),strict=True))
