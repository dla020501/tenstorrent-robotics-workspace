"""Changed property fixtures cannot earn native execution or open a device."""
import hashlib

import pytest

from . import decplm_parameter_native as native
from .storage import write_json


def test_unchecked_connected_physics_cannot_open_mutable_task(tmp_path,monkeypatch):
    from . import decplm_parameter_env as env
    monkeypatch.setattr(env,'DATA',tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Unverified mutable physics opened hardware')
    monkeypatch.setattr(env,'ParameterizedNpuWorld',forbidden)
    with pytest.raises(ValueError,match='independently checked connected native physics'):
        env.ParameterizedTrainingNpuEnv()


@pytest.mark.parametrize('component',['contacts','mechanics'])
def test_unvalidated_contact_or_gain_operator_cannot_enter_native_execution(tmp_path,monkeypatch,component):
    from . import decplm_parameter_operators as operators
    monkeypatch.setattr(operators,'DATA',tmp_path)
    with pytest.raises(ValueError,match='complete CPU/independent reference gates'):
        operators.native(component)


def test_unvalidated_mutable_model_cannot_enter_native_execution(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'DATA',tmp_path)
    # Rejection occurs before importing Torch/TTNN or opening hardware.
    with pytest.raises(ValueError,match='independent serial/batched CPU validation'):
        native.native(4)


def test_mutated_property_fixture_invalidates_the_cpu_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'DATA',tmp_path)
    monkeypatch.setattr(native,'source_hashes',lambda:{'source':'current'})
    root=tmp_path/'decplm';directory=root/'parameterized-core';directory.mkdir(parents=True)
    (root/'scene-mjx.mjb').write_bytes(b'full-model hash fixture')
    fixture=directory/'parameters-0.npz';fixture.write_bytes(b'validated floating model arrays')
    report={'passed':True,'policy':native.POLICY,'source_sha256':{'source':'current'},
        'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
        'cases':[{'passed':True}]*8,'stages':[{'name':n} for n in native.STAGES],
        'fixtures_sha256':{fixture.name:hashlib.sha256(fixture.read_bytes()).hexdigest()}}
    write_json(directory/'reference.json',report)
    assert native.checked_reference()[2]==report
    fixture.write_bytes(b'changed mass array')
    with pytest.raises(ValueError,match='fixture changed'):
        native.native(1)
