"""Original-policy box/mesh backend requires complete switching/physics proof."""
from pathlib import Path
import pytest
from fastapi import HTTPException

from .storage import ROOT,write_json
from . import web,mujoco_mesh_status


def test_full_box_geometry_proof_without_switching_cannot_start_task(monkeypatch):
    from .mujoco_box_task_env import checked_ready
    monkeypatch.setattr(mujoco_mesh_status,'status',lambda _:dict(nativeccd_box=dict(connected=dict(verified=True),
        ground_storage=dict(native_verified=True,connected_switching_verified=False))))
    with pytest.raises(ValueError,match='switching physics proof'):checked_ready(ROOT/'outputs/tt_isaac/source_nominal')


def test_new_backend_is_ready_after_all_current_component_and_switching_proofs():
    from .mujoco_box_task_env import checked_ready,PROFILE
    from .mujoco_box_task_status import adapter
    from .mujoco_nativeccd_ground_world import MujocoNativeCCDGroundWorld
    from .mujoco_box_task_env import RecordedGroundWorld
    assert PROFILE=='mujoco-box-task-v1' and issubclass(RecordedGroundWorld,MujocoNativeCCDGroundWorld)
    inputs=checked_ready(ROOT/'outputs/tt_isaac/source_nominal')['contract']['inputs_sha256']
    assert any(p.endswith('mujoco_nativeccd_ground_world.py') for p in inputs)
    value=adapter(ROOT/'outputs/tt_isaac',mujoco_mesh_status.status(ROOT/'outputs/tt_isaac'))
    assert value['ready'] and not value['full_task_success_verified'] and not value['checkpoint_resume_supported']


@pytest.mark.parametrize('option',[dict(resume_from='old'),dict(physics_profile='mass-gains-events'),dict(controls=751),dict(coupled_drives=True)])
def test_unsupported_preset_combinations_reject_before_launch(tmp_path,option):
    from .mujoco_box_task_launch import launch
    r=web.DecplmRequest(physics_backend='mujoco-box',**option)
    with pytest.raises(HTTPException) as error:launch(r,tmp_path,[])
    assert error.value.status_code==422


def test_pending_new_backend_launch_is_visible_without_cpu_or_native_success(tmp_path):
    from .decplm_jobs import read_rollout
    path=tmp_path/'new-box-policy'
    write_json(path/'launch.json',dict(kind='mujoco-box-task-launch-v1',id=path.name,state='starting',requested_controls=750,controls=0,task_success=False))
    r=read_rollout(path)
    assert r['id']==path.name and r['state']=='starting' and r['requested_controls']==750 and not r['task_success']
