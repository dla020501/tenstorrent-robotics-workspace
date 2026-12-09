"""Acceptance gates must reject missing/duplicated contact manifold corners."""
import numpy as np
import pytest
from .decplm_chunks import check_native_manifolds


def manifold():
    return [np.array([-.01,-.01,1.,1.],dtype='float32'),
            np.array([[0.,0.,0.],[.1,0.,0.],[0.,0.,0.],[0.,0.,0.]],dtype='float32'),
            np.broadcast_to(np.eye(3,dtype='float32'),(4,3,3)).copy()]


def test_contact_gate_accepts_permutation_but_rejects_duplicate_corners():
    expected=manifold();actual=[a[[1,0,2,3]].copy() for a in expected]
    _,errors=check_native_manifolds(actual,expected,4)
    assert errors==[0.,0.,0.]
    actual[1][1]=actual[1][0]
    with pytest.raises(AssertionError,match='manifold mismatch'):
        check_native_manifolds(actual,expected,4)


def test_contact_gate_rejects_missing_contacts_and_nonfinite_inactive_slots():
    expected=manifold();actual=[a.copy() for a in expected]
    actual[0][0]=1.
    with pytest.raises(AssertionError):check_native_manifolds(actual,expected,4)
    actual=[a.copy() for a in expected];actual[1][-1,0]=np.nan
    with pytest.raises(AssertionError,match='Non-finite'):check_native_manifolds(actual,expected,4)
