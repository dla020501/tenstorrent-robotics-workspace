"""Incomplete/stale CPU or predecessor evidence cannot launch SDK hardware."""
import fcntl
import sys

import pytest

from . import decplm_sdk_tgs_native as native
from . import decplm_sdk_tgs_followthrough as follow
from .decplm_parameter_world import digest
from .storage import read_json,write_json


@pytest.fixture
def sealed_cpu(tmp_path,monkeypatch):
    from . import decplm_sdk_parameters as settings
    from . import decplm_tgs_variable_native as variable
    directory=tmp_path/'decplm/tgs-sdk-profile';directory.mkdir(parents=True)
    source=tmp_path/'source.cpp';source.write_text('unchanged source helper')
    rigid=tmp_path/'third_party/PhysX-5.4.2/physx/source/lowleveldynamics/src/DyBodyCoreIntegrator.h'
    rigid.parent.mkdir(parents=True);rigid.write_text('pinned rigid helper')
    fixtures={}
    for name in [*[f'frame-{i}.npz' for i in range(8)],'rigid-branches.npz']:
        file=directory/name;file.write_bytes(name.encode());fixtures[name]=digest(file)
    report=dict(passed=True,cpu_full_sdk_parameter_systems_verified=True,sampled_mass_gains_materials_preserved=True,
        scene_cases=[dict(case=i,passed=True,full_scene_dofs=54,position_iterations=16,velocity_iterations=1,
            final_velocity_pose_clock_motion_drive_unchanged=True) for i in range(8)],
        rigid_cases=[dict(passed=True,count=64)],inputs_sha256={str(source):digest(source)},fixtures_sha256=fixtures,
        rigid_oracle=dict(source_sha256=digest(rigid),foundation_headers_sha256={str(source):digest(source)}),
        cpp_oracle=dict(source_rows=dict(source_sha256={str(source):digest(source)}),joint_source_sha256={}))
    write_json(directory/'reference.json',report)
    monkeypatch.setattr(native,'DATA',tmp_path);monkeypatch.setattr(native,'ROOT',tmp_path)
    monkeypatch.setattr(settings,'checked',lambda:(tmp_path,{},{}))
    monkeypatch.setattr(variable,'checked',lambda:(tmp_path/'variable',{},tmp_path/'old',{}))
    return directory,source


@pytest.mark.parametrize('change',['duplicate_case','missing_case','missing_rigid_branches','wrong_iterations'])
def test_incomplete_full_scene_evidence_rejected(sealed_cpu,change):
    directory,_=sealed_cpu;report=read_json(directory/'reference.json')
    if change=='duplicate_case':report['scene_cases'][-1]['case']=0
    elif change=='missing_case':report['scene_cases'].pop()
    elif change=='missing_rigid_branches':report['rigid_cases']=[]
    else:report['scene_cases'][0]['velocity_iterations']=0
    write_json(directory/'reference.json',report)
    with pytest.raises(ValueError,match='complete full-scene'):native.checked_cpu()


@pytest.mark.parametrize('target',['source','fixture','header'])
def test_changed_sealed_dependency_rejected(sealed_cpu,target):
    directory,source=sealed_cpu
    if target=='fixture':source=directory/'frame-7.npz'
    elif target=='header':
        source=native.ROOT/'third_party/PhysX-5.4.2/physx/source/lowleveldynamics/src/DyBodyCoreIntegrator.h'
    source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):native.checked_cpu()


def test_cpu_cannot_replace_actual_variable_native_gate(sealed_cpu,monkeypatch):
    from . import decplm_tgs_variable_world as variable
    def missing():raise ValueError('actual variable proof missing')
    monkeypatch.setattr(variable,'checked_native',missing)
    with pytest.raises(ValueError,match='actual variable proof'):native.checked()


def test_sdk_busy_export_never_imports_tt_or_publishes_contract(sealed_cpu,monkeypatch,tmp_path):
    directory,_=sealed_cpu
    monkeypatch.setattr(native,'checked',lambda:(directory,{},tmp_path,{},tmp_path,dict(programs={})))
    monkeypatch.setattr(native,'checked_preflight',lambda:{})
    monkeypatch.setattr(native.site,'addsitedir',lambda *a:None)
    monkeypatch.setitem(sys.modules,'tt_jax',None)
    lockfile=tmp_path/'physical.lock';monkeypatch.setattr(native,'device_lock_path',lambda:lockfile)
    for name in ('TT_VISIBLE_DEVICES','JAX_PLATFORMS','TMPDIR'):monkeypatch.setenv(name,'before-test')
    with lockfile.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):native.export()
    assert not (directory/'native-programs/contract.json').exists()


@pytest.mark.parametrize('state,steps',[('failed',[]),('waiting',[]),('checked',[]),
    ('checked',[dict(mode='export',state='finished',exit_code=0),dict(mode='run',state='failed',exit_code=1)])])
def test_predecessor_exit_does_not_imply_native_success(tmp_path,monkeypatch,state,steps):
    monkeypatch.setattr(follow,'DATA',tmp_path)
    write_json(tmp_path/'decplm/tgs-variable-frame/followthrough.json',
        dict(pid=123,state=state,steps=steps,native_iteration_runtime_verified=True))
    with pytest.raises(ValueError,match='successfully completed actual variable'):follow.require_predecessor(123)
