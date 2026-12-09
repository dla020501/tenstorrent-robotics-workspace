"""Adding supported shape slots must preserve every recorded Jacobian/force row."""
import numpy as np
import pytest

from .decplm_contact_layout import extend_recorded_system


def test_extension_keeps_all_existing_rows_and_only_adds_inactive_constraints():
    first={'contact_start':2,'contact_stop':4};last={'contact_start':8,'contact_stop':9}
    middle={'contact_start':6,'contact_stop':8};old=[first,last];new=[first,middle,last]
    jac=np.arange(22,dtype='float32').reshape(11,2);weight=np.arange(11,dtype='float32')
    target=weight+100;friction=np.arange(15,dtype='float32').reshape(3,5)
    actual=extend_recorded_system(friction,jac,weight,target,old,new,2,np.ones((5,5),dtype='float32'))
    mapped=np.r_[np.arange(8),np.arange(14,17)]
    np.testing.assert_array_equal(actual[1][mapped],jac)
    np.testing.assert_array_equal(actual[2][mapped],weight)
    np.testing.assert_array_equal(actual[3][mapped],target)
    assert np.count_nonzero(actual[1][8:14])==np.count_nonzero(actual[2][8:14])==np.count_nonzero(actual[3][8:14])==0
    np.testing.assert_array_equal(actual[0][[0,1,4]],friction)
    with pytest.raises(ValueError,match='removed or relabeled'):
        extend_recorded_system(friction,jac,weight,target,old,[first,middle],2,np.ones((4,5)))
