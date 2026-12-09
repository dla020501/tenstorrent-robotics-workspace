"""CPU-only tests for USD interoperability and HTTP validation boundaries."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pxr import Usd, UsdGeom, UsdPhysics

from .physics import Config, initial_state, initial_spatial_state
from .usd_scene import author_scene, export_playback, read_initial_state, read_joint_anchors
from . import web
from .jax_manifold import POLICY as MANIFOLD_POLICY
from .jax_newton import POLICY as SOLVER_POLICY


def test_interval_force_profile_requires_coupled_physics(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    response=TestClient(web.app).post('/api/decplm/rollouts',json={'physics_profile':'mass-gains-events'})
    assert response.status_code==422 and 'coupled backend' in response.json()['detail']


def test_interval_force_profile_rejects_unverified_connected_execution(tmp_path,monkeypatch):
    from . import decplm_wrench_env
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    def reject(root):
        assert root==tmp_path/'source_nominal/decplm'
        raise ValueError('Unverified actual forced scene')
    monkeypatch.setattr(decplm_wrench_env,'checked_connected',reject)
    response=TestClient(web.app).post('/api/decplm/rollouts',json={
        'physics_profile':'mass-gains-events','joint_speed_limits':True,'coupled_drives':True})
    assert response.status_code==503 and 'Unverified actual forced scene' in response.json()['detail']


def test_usd_physics_roundtrip(tmp_path):
    config = Config(environments=37)
    path = tmp_path / "input.usda"
    author_scene(path, config)
    actual = read_initial_state(path, config)
    expected = initial_state(config)
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected))
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdPhysics.Scene(stage.GetPrimAtPath("/World/PhysicsScene")).GetGravityMagnitudeAttr().Get() > 9.8
    assert stage.GetPrimAtPath("/World/Body_00036").HasAPI(UsdPhysics.CollisionAPI)


def test_recorded_state_export_has_physics_disabled(tmp_path):
    config = Config(environments=1024)
    frames = [{"step": 0, "z": [2.0, 3.0]}, {"step": 12, "z": [1.0, 2.0]}]
    path = tmp_path / "playback.usda"
    report = export_playback(path, config, frames)
    stage = Usd.Stage.Open(str(path))
    assert report["exported_bodies"] == 2
    assert stage.GetRootLayer().customLayerData["simulated_environments"] == 1024
    prim = stage.GetPrimAtPath("/World/Body_00000")
    assert not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
    attr = prim.GetAttribute("xformOp:translate")
    assert attr.GetTimeSamples() == [0, 12]
    assert attr.Get(12)[2] == 1.0


def test_spatial_usd_velocity_material_and_exported_xyz(tmp_path):
    config = Config(scenario="projectile", environments=37, friction=0.4)
    path = tmp_path / "spatial.usda"
    author_scene(path, config)
    actual, expected = read_initial_state(path, config), initial_spatial_state(config)
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected))
    stage = Usd.Stage.Open(str(path))
    material = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/World/Material"))
    assert abs(material.GetDynamicFrictionAttr().Get() - 0.4) < 1e-7
    frames = [{"step": 0, "z": [3.0], "position_xyz": [[100.0, 20.0, 3.0]]},
              {"step": 12, "z": [2.0], "position_xyz": [[101.0, 19.0, 2.0]]}]
    playback = tmp_path / "spatial-playback.usda"
    export_playback(playback, config, frames)
    stage = Usd.Stage.Open(str(playback))
    assert tuple(stage.GetPrimAtPath("/World/Body_00000").GetAttribute("xformOp:translate").Get(12)) == (101, 19, 2)
    # Ground must cover original world-space lanes even when a subset is exported.
    ground = stage.GetPrimAtPath("/World/Ground")
    center = ground.GetAttribute("xformOp:translate").Get()
    size = ground.GetAttribute("xformOp:scale").Get()
    assert center[0]-size[0]/2 <= 100 and center[0]+size[0]/2 >= 101


def test_pair_bodies_mass_ratio_and_playback(tmp_path):
    config = Config(scenario="collision", environments=37, mass_ratio=2)
    path = tmp_path/"pair.usda"
    author_scene(path, config)
    p, v = read_initial_state(path, config)
    assert p.shape == v.shape == (37, 2, 3)
    stage = Usd.Stage.Open(str(path))
    assert UsdPhysics.MassAPI(stage.GetPrimAtPath("/World/Body_00001")).GetMassAttr().Get() == 2
    frames = [{"step": 0, "z": [0.5, 0.5], "position_xyz": [[-1,0,.5],[1,0,.5]]},
              {"step": 12, "z": [0.5, 0.5], "position_xyz": [[-.5,0,.5],[.5,0,.5]]}]
    out = tmp_path/"pair-playback.usda"
    report = export_playback(out, config, frames)
    stage = Usd.Stage.Open(str(out))
    assert report["exported_bodies"] == 2
    assert stage.GetRootLayer().customLayerData["displayed_environments"] == 1
    assert not stage.GetPrimAtPath("/World/Body_00002")
    assert stage.GetPrimAtPath("/World/Body_00001").GetAttribute("xformOp:translate").Get(12)[0] == .5


def test_prismatic_schema_drive_anchors_and_recording(tmp_path):
    config = Config(scenario="prismatic", environments=3)
    path = tmp_path/"joint.usda"
    author_scene(path, config)
    p, v = read_initial_state(path, config)
    anchors = read_joint_anchors(path, config)
    assert np.max(abs(p[:, 0]-anchors[:, 0]-config.joint_displacement)) < 1e-6
    stage = Usd.Stage.Open(str(path))
    joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath("/World/Joint_00000"))
    assert joint.GetAxisAttr().Get() == "X"
    assert joint.GetBody1Rel().GetTargets()[0] == "/World/Body_00000"
    drive = UsdPhysics.DriveAPI(joint.GetPrim(), "linear")
    assert drive.GetStiffnessAttr().Get() == config.joint_stiffness
    frames = [{"step": 0, "z": [2.0], "position_xyz": [[.8,0,2]]}]
    out = tmp_path/"joint-playback.usda"
    export_playback(out, config, frames)
    playback = Usd.Stage.Open(str(out))
    assert not UsdPhysics.PrismaticJoint(playback.GetPrimAtPath("/World/Joint_00000")).GetJointEnabledAttr().Get()


def test_http_validation_and_artifact_allowlist(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "DATA", tmp_path)
    client = TestClient(web.app)
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["service"] == "tt-isaac"
    assert client.get("/api/status").json()["runs"] == []
    for payload in [{"environments": 0}, {"steps": 2001}, {"driver": "cpu"}, {"restitution": 1.1},
                    {"execution_mode": "unknown"}, {"execution_mode": "trace"},
                    {"scenario": "collision", "execution_mode": "fused"},
                    {"scenario": "collision", "execution_mode": "trace", "trace_batch": 0},
                    {"scenario": "unknown"}, {"friction": -0.1}, {"horizontal_speed": 11}]:
        assert client.post("/api/runs", json=payload).status_code == 422
    for payload in [{"scenario":"prismatic", "joint_limit":.5},
                    {"scenario":"prismatic", "joint_stiffness":1000, "joint_mass":.1, "dt":1/30}]:
        assert client.post("/api/runs", json=payload).status_code == 422
    assert client.get("/api/runs/invalid").status_code == 404
    assert client.get("/api/runs/0000000000000000/artifacts/worker.log").status_code == 404


def test_decplm_compile_pass_does_not_claim_task_success(tmp_path, monkeypatch):
    from . import decplm_status
    from .storage import write_json
    monkeypatch.setattr(decplm_status,"DATA",tmp_path)
    write_json(tmp_path/'decplm'/'mjx-tt-step.json',{'passed':True,'state':'passed','platform':'tt'})
    for name in ('component-pipeline-metal.json','component-pipeline-case1-metal.json','component-pipeline-case2-metal.json'):
        write_json(tmp_path/'decplm'/name,{'passed':True,'state':'passed'})
    client=TestClient(web.app)
    result=client.get('/api/decplm/status').json()
    assert result['target']=='Decentralized-Pinch-Lift-Move'
    assert not result['task_success'] and not result['full_npu_task_ready']
    assert result['articulated_dynamics']['passed']
    assert result['probes'][0]['passed']
    assert client.get('/api/decplm/log/not-registered.log').status_code==404


def test_live_training_reserves_evaluation_before_device_initialization(tmp_path,monkeypatch):
    import subprocess,sys
    from .storage import write_json,read_json
    from .decplm_jobs import read_training
    monkeypatch.setattr(web,'DATA',tmp_path)
    # A real process handle exercises startup ownership without opening hardware.
    process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)',
                              'tt_isaac.decplm_train','--id','busy-original-training'])
    directory=tmp_path/'source_nominal/decplm/training/busy-original-training'
    write_json(directory/'status.json',{'id':'busy-original-training','state':'initializing','pid':process.pid})
    try:
        assert read_training(directory)['state']=='initializing'
        response=TestClient(web.app).post('/api/decplm/rollouts',json={'controls':750})
        assert response.status_code==409 and 'training' in response.json()['detail']
    finally:process.terminate();process.wait(timeout=5)
    assert read_training(directory)['state']=='failed'
    assert read_json(directory/'status.json')['state']=='failed'


def test_native_learner_reserves_gaps_between_its_physical_jobs(tmp_path,monkeypatch):
    import subprocess,sys
    from .storage import write_json
    from .decplm_jobs import read_native_learner_followthrough
    monkeypatch.setattr(web,'DATA',tmp_path)
    process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)',
                              'tt_isaac.decplm_native_learner_followthrough'])
    path=tmp_path/'source_nominal/decplm/native-learner-followthrough.json'
    state={'pid':process.pid,'state':'coupled-actual-ppo-export'}
    write_json(path,state)
    try:
        assert read_native_learner_followthrough(tmp_path)['live']
        response=TestClient(web.app).post('/api/decplm/rollouts',json={'controls':750})
        assert response.status_code==409 and 'Native learner' in response.json()['detail']
        write_json(path,{**state,'state':'checked'})
        assert not read_native_learner_followthrough(tmp_path)['live']
    finally:process.terminate();process.wait(timeout=5)
    write_json(path,state)
    assert not read_native_learner_followthrough(tmp_path)['live']


@pytest.mark.parametrize("module,report,live_state,terminal_state",[
    ("tt_isaac.decplm_parameter_operator_followthrough","parameterized-operators-followthrough.json","contacts-export","checked"),
    ("tt_isaac.decplm_parameter_connected","parameterized-connected/native.json","initializing","native_recorded"),
    ("tt_isaac.decplm_material_followthrough","materials/followthrough.json","waiting_for_full_interval_evaluation","checked"),
    ("tt_isaac.decplm_patch_followthrough","tgs-contact/followthrough.json","waiting_for_native_materials","checked"),
    ("tt_isaac.decplm_tgs_row_followthrough","tgs-rows/followthrough.json","export","checked"),
    ("tt_isaac.decplm_tgs_island_followthrough","tgs-island/followthrough.json","export","checked"),
    ("tt_isaac.decplm_tgs_connected_followthrough","tgs-island/connected/followthrough.json","record","checked"),
    ("tt_isaac.decplm_tgs_task_followthrough","tgs-island/task-followthrough.json","run","checked"),
])
def test_live_mutable_operator_validation_reserves_evaluation(tmp_path,monkeypatch,module,report,live_state,terminal_state):
    import subprocess,sys
    from .storage import write_json
    from .decplm_jobs import read_parameter_validation_owners
    monkeypatch.setattr(web,'DATA',tmp_path)
    process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)',
                              module])
    path=tmp_path/'source_nominal/decplm'/report
    state={'pid':process.pid,'state':live_state};write_json(path,state)
    try:
        assert read_parameter_validation_owners(tmp_path)[0]['live']
        response=TestClient(web.app).post('/api/decplm/rollouts',json={'controls':750})
        assert response.status_code==409 and 'Mutable model validation' in response.json()['detail']
        write_json(path,{**state,'state':terminal_state})
        assert not read_parameter_validation_owners(tmp_path)[0]['live']
    finally:process.terminate();process.wait(timeout=5)
    write_json(path,state)
    assert not read_parameter_validation_owners(tmp_path)[0]['live']


def test_physical_device_lock_is_shared_between_model_profiles(tmp_path,monkeypatch):
    import fcntl
    import pytest
    from . import storage
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    first=storage.device_lock_path(0)
    monkeypatch.setattr(storage,'DATA',tmp_path/'another-model')
    second=storage.device_lock_path(0)
    assert first==second
    with first.open('w') as owner,second.open('w') as contender:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):fcntl.flock(contender,fcntl.LOCK_EX|fcntl.LOCK_NB)


def test_original_policy_job_validation_and_physical_exclusion(tmp_path,monkeypatch):
    import fcntl
    from . import storage
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    client=TestClient(web.app)
    for payload in ({'controls':0},{'controls':1501},{'render_every':0}):
        assert client.post('/api/decplm/rollouts',json=payload).status_code==422
    assert client.post('/api/decplm/rollouts',json={'controls':1}).status_code==503
    with storage.device_lock_path().open('w') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert client.post('/api/decplm/rollouts',json={'controls':1}).status_code==409
    assert client.get('/api/decplm/rollouts/missing').status_code==404


def test_experimental_physics_requires_connected_validation_and_trace_audit(tmp_path,monkeypatch):
    from .storage import write_json
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    root=tmp_path/'source_nominal/decplm'
    for name in ['runtime/schema.json','scene-mjx.mjb','control/high/codegen/graph_0/main.py',
                 'control/low/codegen/graph_0/main.py','control/controller/codegen/graph_0/main.py']:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.touch()
    write_json(root/'component-world-compact-trace-metal.json',{'passed':True})
    client=TestClient(web.app)
    assert client.post('/api/decplm/rollouts',json={'coupled_drives':True}).status_code==422
    assert client.post('/api/decplm/rollouts',json={'coupled_drives':True,'joint_speed_limits':True}).status_code==503
    assert client.post('/api/decplm/rollouts',json={'coupled_drive_typo':True}).status_code==422
    assert client.post('/api/decplm/rollouts',json={'broadphase_trace':True}).status_code==422
    request={'broadphase_variant':'flat2d','dynamics_variant':'flat2d','broadphase_trace':True}
    assert client.post('/api/decplm/rollouts',json=request).status_code==422
    request['audit_broadphase']=True
    assert client.post('/api/decplm/rollouts',json=request).status_code==503
    write_json(root/'component-world-compact-trace-flat2d-flat2d-metal.json',{'passed':True,
               'contact_manifold_policy':'unique-exact-points-v1','contact_solver_policy':'legacy-newton'})
    assert client.post('/api/decplm/rollouts',json=request).status_code==503
    write_json(root/'component-world-compact-trace-flat2d-flat2d-metal.json',{'passed':True,'contact_manifold_policy':MANIFOLD_POLICY,'contact_solver_policy':SOLVER_POLICY})
    assert client.post('/api/decplm/rollouts',json={'joint_speed_limits':True}).status_code==503
    assert not list(root.glob('rollouts/*/status.json'))


def test_original_policy_job_launch_cancel_and_evidence(tmp_path,monkeypatch):
    import os
    from types import SimpleNamespace
    from .storage import write_json,read_json
    from .decplm_jobs import rollout_dir,read_rollout
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    for name in ['runtime/schema.json','scene-mjx.mjb','control/high/codegen/graph_0/main.py',
                 'control/low/codegen/graph_0/main.py','control/controller/codegen/graph_0/main.py']:
        file=tmp_path/'source_nominal'/'decplm'/name;file.parent.mkdir(parents=True,exist_ok=True);file.touch()
    write_json(tmp_path/'source_nominal'/'decplm'/'component-world-compact-trace-metal.json',{'passed':True})
    write_json(tmp_path/'source_nominal'/'decplm'/'component-world-compact-trace-flat2d-flat2d-metal.json',{'passed':True,'contact_manifold_policy':MANIFOLD_POLICY,'contact_solver_policy':SOLVER_POLICY})
    calls=[]
    def launch(args,**kwargs):
        calls.append((args,kwargs));return SimpleNamespace(pid=os.getpid(),poll=lambda:None)
    monkeypatch.setattr(web.subprocess,'Popen',launch)
    monkeypatch.setattr(web,'children',[])
    client=TestClient(web.app)
    result=client.post('/api/decplm/rollouts',json={'controls':37,'render_every':3})
    assert result.status_code==202
    identifier=result.json()['id'];path=rollout_dir(tmp_path,identifier)
    assert calls[0][0][-4:]==['--controls','37','--render-every','3']
    assert calls[0][1]['env']['TT_ISAAC_DATA']==str(tmp_path/'source_nominal')
    assert calls[0][1]['env']['TT_ISAAC_GRAPH_TRACE']=='1'
    assert calls[0][1]['env']['TT_ISAAC_COMPACT_CONTACTS']=='1'
    assert client.get(f'/api/decplm/rollouts/{identifier}').json()['state']=='starting'
    assert client.post('/api/decplm/rollouts',json={'controls':1}).status_code==409
    assert client.post(f'/api/decplm/rollouts/{identifier}/cancel').status_code==200
    assert (path/'cancel.requested').is_file()
    assert client.get(f'/api/decplm/rollouts/{identifier}/artifacts/status.json').status_code==200
    assert client.get(f'/api/decplm/rollouts/{identifier}/artifacts/worker.log').status_code==404
    assert client.get(f'/api/decplm/rollouts/{identifier}/frames/status.json').status_code==404
    (path/'frame-00001.png').write_bytes(b'fixture')
    assert client.get(f'/api/decplm/rollouts/{identifier}/frames/frame-00001.png').status_code==200
    state=read_json(path/'status.json');state.update(state='finished',task_success=False);write_json(path/'status.json',state)
    assert client.post(f'/api/decplm/rollouts/{identifier}/cancel').status_code==409
    state.update(state='running',pid=999999999);write_json(path/'status.json',state)
    assert read_rollout(path)['state']=='failed'
    assert not read_rollout(path)['task_success']


def test_generated_slice_metadata_is_frozen_without_live_readback(tmp_path):
    import importlib.util
    from types import SimpleNamespace
    from .generated_runtime import freeze_static_slice_indices
    path=tmp_path/'emitted.py'
    path.write_text('''def _main(inputs):
    metadata = ce_cache__main['constant_indices']
    first = ttnn.slice(inputs[0], metadata[0], metadata[1], None)
    second = ttnn.slice(inputs[0], inputs[1], inputs[2], None)
    return first, second
''')
    spec=importlib.util.spec_from_file_location('emitted_slice_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    class Tensor:
        dtype='int32'
        def __init__(self,values):self.values=np.asarray(values,dtype='int32')
        def logical_volume(self):return self.values.size
    reads=[]
    def read(value):reads.append(value);return value.values
    module.ttnn=SimpleNamespace(int32='int32',uint32='uint32',to_torch=read,
                               slice=lambda data,start,end,stride:(start,end))
    module.ce_cache__main={'constant_indices':[Tensor([0,1]),Tensor([4,3])]}
    freeze_static_slice_indices(module,module.ttnn)
    assert len(reads)==2 and module.frozen_slice_index_arguments==2
    dynamic=[Tensor([2,0]),Tensor([3,4])]
    result=module._main([None,*dynamic])
    assert result[0]==([0,1],[4,3])
    assert result[1]==tuple(dynamic) and len(reads)==2


def test_transport_success_requires_motion_in_the_active_command_direction():
    from .decplm_rollout import transport_evidence
    assert not transport_evidence([.3,0],[0,0])[1]
    assert not transport_evidence([.3,0],[-.15,0])[1]
    assert not transport_evidence([0,.3],[.15,0])[1]
    assert transport_evidence([.11,0],[.15,0])[1]
    assert transport_evidence([-.11,0],[-.15,0])[1]


def test_resume_http_requires_stopped_compatible_checkpoint_and_later_control(tmp_path,monkeypatch):
    import os
    from types import SimpleNamespace
    from .storage import write_json
    from . import decplm_checkpoint
    monkeypatch.setattr(web,'DATA',tmp_path)
    monkeypatch.setenv('TT_ISAAC_DEVICE_LOCK_DIR',str(tmp_path/'locks'))
    for name in ['runtime/schema.json','scene-mjx.mjb','control/high/codegen/graph_0/main.py',
                 'control/low/codegen/graph_0/main.py','control/controller/codegen/graph_0/main.py']:
        file=tmp_path/'source_nominal'/'decplm'/name;file.parent.mkdir(parents=True,exist_ok=True);file.touch()
    write_json(tmp_path/'source_nominal'/'decplm'/'component-world-compact-trace-metal.json',{'passed':True})
    write_json(tmp_path/'source_nominal'/'decplm'/'component-world-compact-trace-flat2d-flat2d-metal.json',{'passed':True,'contact_manifold_policy':MANIFOLD_POLICY,'contact_solver_policy':SOLVER_POLICY})
    source=tmp_path/'source_nominal'/'decplm'/'rollouts'/'saved-run'
    write_json(source/'status.json',{'id':'saved-run','state':'finished','controls':8,'task_success':False})
    monkeypatch.setattr(decplm_checkpoint,'load',lambda *a:({'control':8},{}))
    calls=[]
    def launch(args,**kwargs):calls.append(args);return SimpleNamespace(pid=os.getpid(),poll=lambda:None)
    monkeypatch.setattr(web.subprocess,'Popen',launch);monkeypatch.setattr(web,'children',[])
    client=TestClient(web.app)
    assert client.post('/api/decplm/rollouts',json={'resume_from':'../unsafe'}).status_code==422
    assert client.post('/api/decplm/rollouts',json={'resume_from':'missing'}).status_code==404
    assert client.post('/api/decplm/rollouts',json={'resume_from':'saved-run','controls':8}).status_code==422
    assert not calls
    result=client.post('/api/decplm/rollouts',json={'resume_from':'saved-run','controls':20})
    assert result.status_code==202 and result.json()['controls']==8
    assert result.json()['resumed_from']=='saved-run'
    assert calls[0][-2:]==['--resume-from','saved-run']
