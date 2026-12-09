"""Full scene acceptance includes every omitted row and original force address."""
import numpy as np
import pytest
from .storage import ROOT,read_json
from .mujoco_active_rows_connected_status import status
from .mujoco_active_rows_connected_audit import verify_active

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/active-rows-connected-v1'


def test_actual_full_362step_candidate_has_independent_c_and_exact_row_audit():
    s=status(BASE)
    assert s['source_current'] and s['connected_physics_verified'] and s['independent_c_audit_verified']
    assert s['passed_steps']==s['expected_steps']==dict(cases=26,own_state=64,continuations=256,forced_switches=16)
    assert s['packed_steps_verified']>0 and not s['physics_cpu_fallback'] and not s['speedup_verified'] and not s['task_success']


@pytest.fixture
def packet():
    n=read_json(BASE/'native.json')
    row=next(r for r in n['cases'] if r['info']['newton_storage']=='packed64')
    with np.load(BASE/row['output_file']) as a:return {k:a[k].copy() for k in a.files}


@pytest.mark.parametrize('change',['jacobian','target','weight','force','mapping','truncation'])
def test_full_scene_audit_rejects_dropped_rows_changed_mapping_or_observers(packet,change):
    ids=packet['active_mapping'];ids=ids[ids>=0]
    missing=next(i for i in range(12495) if i not in ids)
    if change=='jacobian':packet['active_full_jac'][36+missing*3,0]=np.nextafter(np.float32(0),np.float32(1))
    if change=='target':packet['active_full_target'][36+missing*3]=1.
    if change=='weight':packet['active_full_weight'][36+int(ids[0])*3]+=1.
    if change=='force':packet['efc_force'][36+missing*3]=1.
    if change=='mapping':packet['active_mapping'][0]=missing
    if change=='truncation':packet['active_full_jac']=packet['active_full_jac'][:228]
    with pytest.raises((AssertionError,ValueError)):verify_active(packet)


def test_proven_candidate_retains_original_full_solver_switches():
    n=read_json(BASE/'native.json');rows=n['forced_switches']
    assert len(rows)==16
    for index,row in enumerate(rows):
        if index%2:assert (row['info']['newton_storage'],row['info']['newton_constraint_rows'])==('original',37521)
