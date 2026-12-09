"""원본 epoch 순서 및 나머지 샘플 제외 규약을 검사한다."""
import numpy as np
import pytest
from decplm_mujoco.experiments.audit_ppo_minibatches import compare
from decplm_mujoco.train import minibatch_indices


@pytest.mark.parametrize('size',[10,12])
def test_minibatch_order_matches_actual_released_storage(size):
    row=compare(size,3,3)
    assert row['passed']
    assert row['port_indices'][:3]==row['port_indices'][3:6]==row['port_indices'][6:]
    assert sum(len(ids) for ids in row['port_indices'][:3])==size//3*3


@pytest.mark.parametrize('args',[(0,1,1),(2,3,1),(3,0,1),(3,1,0)])
def test_invalid_minibatches_fail_before_sampling(args):
    with pytest.raises(ValueError):list(minibatch_indices(*args,np.random.default_rng(42)))
