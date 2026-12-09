import numpy as np
import pytest
from tt_isaac.mujoco_preconstraint import select_contacts


def test_exact_activation_and_stable_original_addresses():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    dist = np.array([0, -0., -tiny, tiny, -.1, .2], dtype=np.float32)
    mapping, count = select_contacts(dist, np.zeros_like(dist))
    assert count == 2
    np.testing.assert_array_equal(mapping[:count], [2,4])


def test_margin_is_part_of_activation():
    mapping, count = select_contacts(np.array([.1,.2,.3],np.float32), np.array([.2,.2,.2],np.float32))
    assert count == 1 and mapping[0] == 0


def test_capacity_does_not_silently_truncate():
    assert select_contacts(-np.ones(65,np.float32),np.zeros(65,np.float32)) is None
    mapping, count = select_contacts(-np.ones(64,np.float32),np.zeros(64,np.float32))
    assert count == 64
    np.testing.assert_array_equal(mapping,np.arange(64))


@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_nonfinite_requires_full_path(value):
    assert select_contacts(np.array([value],np.float32),np.zeros(1,np.float32)) is None
    assert select_contacts(np.zeros(1,np.float32),np.array([value],np.float32)) is None


def test_subtraction_overflow_requires_full_path():
    bound=np.finfo(np.float32).max
    assert select_contacts(np.array([-bound],np.float32),np.array([bound],np.float32)) is None


def test_empty_active_set():
    mapping,count=select_contacts(np.ones(100,np.float32),np.zeros(100,np.float32))
    assert count == 0 and mapping.shape == (64,)


def test_dtype_cannot_silently_change_predicate():
    with pytest.raises(ValueError):select_contacts(np.zeros(2,np.float64),np.zeros(2,np.float32))
