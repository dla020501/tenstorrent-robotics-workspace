import numpy as np
import pytest
from tt_isaac.mujoco_preconstraint_selected_audit import check_selection


def fixture():
    dist=np.ones(12495,np.float32);dist[9]=-np.nextafter(np.float32(0),np.float32(1))
    mapping=np.zeros(64,np.int32);mapping[0]=9
    return dist,mapping,np.int32(1),np.int32(0)


def test_subnormal_and_zero_padding():
    ids,fallback=check_selection(*fixture())
    np.testing.assert_array_equal(ids,[9]);assert not fallback


@pytest.mark.parametrize('mutation',['index','padding','count','flag','shape','dtype'])
def test_audit_rejects_corrupt_actual_selection(mutation):
    dist,mapping,count,flag=fixture()
    if mutation=='index':mapping[0]=8
    elif mutation=='padding':mapping[2]=17
    elif mutation=='count':count=0
    elif mutation=='flag':flag=1
    elif mutation=='shape':mapping=mapping[:63]
    elif mutation=='dtype':dist=dist.astype(np.float64)
    with pytest.raises((ValueError,AssertionError)):check_selection(dist,mapping,count,flag)


def test_overflow_preserves_full_count():
    dist=np.ones(12495,np.float32);dist[:65]=-1
    ids,fallback=check_selection(dist,np.arange(64,dtype=np.int32),65,1)
    assert len(ids)==65 and fallback
    with pytest.raises(ValueError):check_selection(dist,np.arange(64,dtype=np.int32),64,0)
