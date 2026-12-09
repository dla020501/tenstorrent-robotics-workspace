"""Stale/missing source material references cannot open native hardware."""
import hashlib

import pytest

from . import decplm_material_native as native
from .storage import write_json


def test_missing_original_material_reference_rejects_before_native_import(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'DATA',tmp_path)
    with pytest.raises(ValueError,match=r'original-source sampler and independent C\+\+/CPU gates'):
        native.native()


def test_changed_shape_material_fixture_invalidates_export(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'DATA',tmp_path)
    monkeypatch.setattr(native,'source_hashes',lambda:{'source':'current'})
    root=tmp_path/'decplm';directory=root/'materials';directory.mkdir(parents=True)
    files={'scene-mjx.mjb':b'complete original model','runtime/schema.json':b'full contact layout',
        'runtime/initial.npz':b'fixed geometry pairs','compact/contract.json':b'full compact groups',
        'interval-wrenches/connected/step-0.npz':b'actual native impulse scale fixture'}
    for name,value in files.items():
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
    fixture=directory/'pairs-0.npz';fixture.write_bytes(b'validated shape material tensor')
    sha=lambda name:hashlib.sha256((root/name).read_bytes()).hexdigest()
    report={'passed':True,'policy':native.POLICY,'cases':[{'passed':True}]*5,
        'projection_cases':[{'passed':True}],'sampler':{'passed':True},'source_sha256':{'source':'current'},
        'model_sha256':sha('scene-mjx.mjb'),'contact_layout_sha256':sha('runtime/schema.json'),
        'initial_layout_sha256':sha('runtime/initial.npz'),'compact_layout_sha256':sha('compact/contract.json'),
        'projection_scale_source_sha256':sha('interval-wrenches/connected/step-0.npz'),
        'fixtures_sha256':{fixture.name:hashlib.sha256(fixture.read_bytes()).hexdigest()}}
    write_json(directory/'reference.json',report)
    assert native.checked_reference()[2]==report
    fixture.write_bytes(b'changed static or dynamic friction')
    with pytest.raises(ValueError,match='Material fixture changed'):native.export()
