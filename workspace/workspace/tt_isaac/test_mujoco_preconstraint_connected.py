import numpy as np
import pytest
from tt_isaac import mujoco_preconstraint_connected_audit as audit
from tt_isaac.storage import ROOT


def fixture(monkeypatch):
    monkeypatch.setattr(audit,'DATA',ROOT/'outputs/tt_isaac/source_nominal')
    ids=np.array([0,13,99]);rows=np.r_[np.arange(36),36+(3*ids[:,None]+np.arange(3)).ravel()]
    dist=np.ones(12495,np.float32);dist[ids]=-.001
    mapping=np.zeros(64,np.int32);mapping[:3]=ids
    actual={'active_dist':dist,'active_mapping':mapping,'active_status':np.array([0,3,0,0,0,0,0,0],np.int32),
        'active_jac':np.zeros((228,54),np.float32),'active_weight':np.zeros(228,np.float32),
        'active_target':np.zeros(228,np.float32),'active_force':np.arange(228,dtype=np.float32),
        'active_friction':np.ones((64,5),np.float32),'efc_force':np.zeros(37521,np.float32)}
    with np.load(audit.DATA/'decplm/mujoco-adaptive/allrows-solver-v2/metadata.npz') as a:actual['active_friction'][:3]=a['friction'][ids]
    actual['efc_force'][rows]=actual['active_force'][:len(rows)]
    return actual


def test_original_force_addresses_are_preserved(monkeypatch):audit.verify_active(fixture(monkeypatch))


@pytest.mark.parametrize('change',['force','padding','material','count','omitted'])
def test_actual_snapshot_corruption_rejected(monkeypatch,change):
    actual=fixture(monkeypatch)
    if change=='force':actual['efc_force'][37520]=1
    if change=='padding':actual['active_jac'][227,0]=np.nextafter(np.float32(0),np.float32(1))
    if change=='material':actual['active_friction'][1,0]+=1
    if change=='count':actual['active_status'][1]=2
    if change=='omitted':actual['active_dist'][100]=-np.nextafter(np.float32(0),np.float32(1))
    with pytest.raises((ValueError,AssertionError)):audit.verify_active(actual)
