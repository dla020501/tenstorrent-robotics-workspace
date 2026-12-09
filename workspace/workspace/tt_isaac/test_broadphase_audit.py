"""A diagnostic mismatch must reject native bits, never repair dispatch on CPU."""
from types import SimpleNamespace
import numpy as np
import pytest
from .decplm_world import NpuWorld


def test_read_only_broadphase_audit_rejects_without_replacing_native_bits():
    world=NpuWorld.__new__(NpuWorld)
    world.steps=12;world.broadphase_audit_steps=0
    world.read=lambda names:{'geom_xpos':np.zeros((2,3)),'geom_xmat':np.zeros((2,3,3))}
    world.ttnn=SimpleNamespace(to_torch=lambda value:SimpleNamespace(numpy=lambda:value))
    world.broadphase_oracle=SimpleNamespace(evaluate=lambda *args:(np.array([0,1]),np.array([1])))
    bits=[np.array([1,1],dtype='uint32'),np.array([1],dtype='uint32')]
    original=[x.copy() for x in bits]
    with pytest.raises(RuntimeError,match='independent diagnostic AABBs'):world.audit_broadphase(bits)
    assert world.broadphase_audit_steps==0 and world.steps==12
    assert world.broadphase_audit_failure['mismatches']=={'pairs':[0],'groups':[]}
    for actual,expected in zip(bits,original):np.testing.assert_array_equal(actual,expected)
    world.audit_broadphase([np.array([0,1],dtype='uint32'),np.array([1],dtype='uint32')])
    assert world.broadphase_audit_steps==1 and world.steps==12
