"""객체 id가 재사용되어도 다른 정책의 가중치가 섞이지 않아야 한다."""
import gc
import torch
import pytest
from torch import nn
from decplm_mujoco.backend import Backend


class TensorCopies:
    float32=torch.float32
    TILE_LAYOUT='tile'

    def __init__(self):self.released=[]

    def from_torch(self,value,**kwargs):return value.clone()

    def deallocate(self,value):self.released.append(value)


@pytest.fixture
def backend():
    engine=Backend('cpu');engine.tt=TensorCopies()
    return engine


@pytest.mark.parametrize('new_size',[12,128])
def test_reused_identity_reloads_values_even_with_same_version_or_shape(backend,new_size):
    old=nn.Parameter(torch.full((128,),3.))
    replacement=nn.Parameter(torch.full((new_size,),7.))
    previous=backend._weight(old)
    # 캐시 키의 충돌을 강제해 id 재사용의 발생 확률에 의존하지 않고 재현한다.
    backend.weight_cache[(id(replacement),False)]=backend.weight_cache.pop((id(old),False))
    actual=backend._weight(replacement)
    torch.testing.assert_close(actual,torch.full((1,new_size),7.))
    assert backend.tt.released[0] is previous


def test_inplace_optimizer_update_invalidates_live_weight(backend):
    weight=nn.Parameter(torch.ones(4,3))
    original=backend._weight(weight,transpose=True)
    assert backend._weight(weight,transpose=True) is original
    with torch.no_grad():weight.add_(2)
    torch.testing.assert_close(backend._weight(weight,transpose=True),torch.full((3,4),3.))
    assert backend.tt.released[0] is original


def test_expired_policies_release_npu_allocations_without_pinning_parameters(backend):
    import weakref
    live=nn.Parameter(torch.ones(3));live_copy=backend._weight(live)
    for _ in range(30):
        expired=nn.Parameter(torch.ones(128))
        reference=weakref.ref(expired)
        backend._weight(expired);del expired;gc.collect()
        assert reference() is None
        backend.prune_weight_cache()
        assert len(backend.weight_cache)==1
    assert backend._weight(live) is live_copy
