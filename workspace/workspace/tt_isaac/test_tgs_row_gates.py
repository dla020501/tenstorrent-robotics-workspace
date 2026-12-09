"""TGS numeric components cannot bypass complete original-scene evidence."""
import pytest

from . import decplm_tgs_row_native as native
from .storage import write_json
from .decplm_parameter_world import digest


def test_missing_full_original_tgs_reference_rejects_before_hardware(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'DATA',tmp_path)
    for action in (native.export,native.native):
        with pytest.raises(ValueError,match='complete original-scene TGS row evidence'):action()


@pytest.mark.parametrize('change',['source','sdk_header','fixture'])
def test_changed_tgs_physical_inputs_or_sdk_source_rejects(tmp_path,monkeypatch,change):
    monkeypatch.setattr(native,'DATA',tmp_path)
    d=tmp_path/'decplm/tgs-rows';d.mkdir(parents=True)
    source=d/'source.py';source.write_text('validated row and spatial response implementation')
    header=d/'PxVecMath.h';header.write_text('pinned SIMD source')
    fixture=d/'normal-0.npz';fixture.write_bytes(b'full original scene rows')
    report=dict(passed=True,full_scene=[{}]*8,pair_slots=7757,normal_prepare_verified=True,normal_iteration_verified=True,
        friction_prepare_verified=True,friction_iteration_verified=True,scene_tensor_chain_verified=True,
        inputs_sha256={str(source):digest(source)},cpp_oracle={'source_sha256':{str(header):digest(header)}},
        fixtures_sha256={fixture.name:digest(fixture)})
    write_json(d/'reference.json',report)
    target={'source':source,'sdk_header':header,'fixture':fixture}[change];target.write_bytes(b'changed after verification')
    for action in (native.export,native.native):
        with pytest.raises(ValueError,match='(source/input changed|SIMD header changed|fixture changed)'):action()
