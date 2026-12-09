"""Unverified variable solver state must never reach physical execution."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path

import pytest

from . import decplm_tgs_variable_native as native
from . import decplm_tgs_variable_world as world
from . import decplm_tgs_variable_followthrough as follow
from .storage import read_json,write_json
from .decplm_parameter_world import digest


@pytest.fixture
def cpu_evidence(tmp_path,monkeypatch):
    from . import decplm_tgs_world as old
    directory=tmp_path/'decplm/tgs-variable-frame';directory.mkdir(parents=True)
    source=tmp_path/'source.cpp';source.write_text('sealed SDK numeric source')
    fixtures={}
    for i in range(8):
        file=directory/f'frame-{i}.npz';file.write_bytes(bytes([i]));fixtures[file.name]=digest(file)
    report=dict(passed=True,cpu_variable_full_scene_systems_verified=True,
        final_velocity_without_pose_advance_verified=True,candidate_counts=[16,1],
        schedule_cases=[dict(passed=True) for _ in range(10)],
        scene_cases=[dict(case=i,passed=True,position_substeps=16,velocity_sweeps=1,
            final_velocity_phase_pose_motion_clock_drive_unchanged=True) for i in range(8)],
        fixtures_sha256=fixtures,inputs_sha256={str(source):digest(source)},
        cpp_oracle=dict(source_rows=dict(source_sha256={str(source):digest(source)}),joint_source_sha256={}))
    write_json(directory/'reference.json',report)
    monkeypatch.setattr(native,'DATA',tmp_path)
    monkeypatch.setattr(old,'checked_native',lambda:(tmp_path,{},{}))
    return directory,source


def test_incomplete_variable_cpu_scene_rejected(cpu_evidence):
    directory,_=cpu_evidence
    report=read_json(directory/'reference.json');report['scene_cases'].pop()
    write_json(directory/'reference.json',report)
    with pytest.raises(ValueError,match='complete full-scene'):native.checked()


@pytest.mark.parametrize('changed',['source','fixture'])
def test_changed_variable_evidence_rejected(cpu_evidence,changed):
    directory,source=cpu_evidence
    file=source if changed=='source' else directory/'frame-7.npz'
    file.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):native.checked()


def test_export_busy_does_not_publish_or_import_tt_backend(cpu_evidence,monkeypatch,tmp_path):
    directory,_=cpu_evidence
    lockfile=tmp_path/'physical.lock'
    monkeypatch.setattr(native,'device_lock_path',lambda:lockfile)
    monkeypatch.setattr(native,'site',type('Site',(),{'addsitedir':lambda *a:None}))
    monkeypatch.setitem(sys.modules,'tt_jax',None)
    # Restore env mutations made while constructing the prospective compiler.
    for key in ('TT_VISIBLE_DEVICES','JAX_PLATFORMS','TMPDIR'):
        monkeypatch.setenv(key,'test-before-export')
    with lockfile.open('a') as held:
        fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):native.export()
    assert not (directory/'native-programs/contract.json').exists()


def test_world_cannot_construct_from_only_cpu_proof(monkeypatch,tmp_path):
    contract=dict(adapter_sha256='adapter',reference_sha256='reference')
    monkeypatch.setattr(native,'checked_export',lambda:(tmp_path,{},None,None,contract))
    def forbidden(*args):raise AssertionError('Unverified solver reached base/device constructor')
    monkeypatch.setattr(world.TgsWorld,'__init__',forbidden)
    with pytest.raises(ValueError,match='actual complete native16/1'):
        world.VariableTgsWorld(None,None,None)


def test_followthrough_checks_real_process_identity_and_physical_lock(tmp_path,monkeypatch):
    lockfile=tmp_path/'physical.lock'
    monkeypatch.setattr(follow,'device_lock_path',lambda:lockfile)
    child=subprocess.Popen([sys.executable,'-m','timeit','-n','1','-r','1','-s','import time','time.sleep(3)'],stdout=subprocess.DEVNULL)
    try:
        deadline=time.monotonic()+2
        while not follow.process_live(child.pid,'timeit') and time.monotonic()<deadline:time.sleep(.01)
        assert follow.process_live(child.pid,'timeit')
        assert not follow.process_live(child.pid,'tt_isaac.decplm_tgs_task')
        assert not follow.process_live(child.pid,'timeit','wrong-run')
        with lockfile.open('a') as held:
            fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert follow.device_busy()
        assert not follow.device_busy()
    finally:
        child.terminate();child.wait(timeout=5)
    assert not follow.process_live(child.pid,'timeit')
