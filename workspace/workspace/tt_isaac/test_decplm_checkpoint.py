"""Checkpoint integrity and continuation boundaries, without opening hardware."""
from collections import deque
from types import SimpleNamespace
import json
import numpy as np
import pytest
from . import decplm_checkpoint as checkpoint


@pytest.fixture
def environment(tmp_path,monkeypatch):
    monkeypatch.setattr(checkpoint,'provenance',lambda directory:{'model':'known','weights':'original'})
    class World:
        directory=tmp_path
        steps=8
        names={name:name for name in checkpoint.PHYSICS_FIELDS}
        def __init__(self):
            self.state={name:np.arange(3,dtype='float32') for name in self.names}
            self.state['time']=np.asarray(.04,dtype='float32')
        def read(self,names):return {name:self.state[name].copy() for name in names}
        def reset(self,**values):self.state.update(values);self.steps=0
        def assign(self,index,value):self.state[index]=value
        def upload(self,value):return value.copy()
    env=SimpleNamespace(world=World(),rng=np.random.default_rng(12),
                        contact_history=[deque([np.array([2.,3.])],maxlen=3)],
                        self_collision_history=[deque([np.array([False,True])],maxlen=3)],
                        _sync_state=lambda:None)
    for name in checkpoint.ENV_FIELDS:setattr(env,name,np.array([[1.,2.]]))
    env.episode_steps=np.array([2]);env.elapsed=np.array([.04])
    report={'id':'real-npu-run','last':{'control':2,'terminated':False,'truncated':False},
            **{key:False for key in checkpoint.SUCCESS_FIELDS}}
    return env,report


def test_checkpoint_restores_policy_history_rng_and_integrated_state(tmp_path,environment):
    env,report=environment;path=tmp_path/'checkpoint.npz'
    checkpoint.save(path,env,[.1,.2],.24,report)
    expected_rng=env.rng.uniform(size=7)
    metadata,values=checkpoint.load(path,tmp_path)
    for name in checkpoint.ENV_FIELDS:getattr(env,name)[:]=0
    env.world.state['qpos'][:]=99;env.contact_history[0].clear()
    checkpoint.restore(env,metadata,values)
    assert env.world.steps==8 and env.episode_steps[0]==2
    np.testing.assert_array_equal(env.world.state['qpos'],np.arange(3,dtype='float32'))
    np.testing.assert_array_equal(env.lower_actions,[[1.,2.]])
    np.testing.assert_array_equal(env.contact_history[0][0],[2.,3.])
    np.testing.assert_array_equal(env.rng.uniform(size=7),expected_rng)
    assert metadata['held_seconds']==.24 and not metadata['success']['task_success']


def test_property_checkpoint_preserves_gains_rng_and_pending_local_force(tmp_path,environment):
    from .decplm_interval_events import IntervalWrenchEvents
    from .decplm_property_checkpoint import PROFILE
    env,report=environment;world=env.world;env.physics_profile=PROFILE
    world.parameter_host={'body_mass':np.ones(54,dtype='float32'),'body_inertia':np.ones((54,3),dtype='float32'),
        'body_subtreemass':np.ones(54,dtype='float32'),'body_invweight0':np.ones((54,2),dtype='float32'),
        'dof_invweight0':np.ones(54,dtype='float32'),'actuator_gainprm':np.zeros((36,10),dtype='float32'),
        'actuator_biasprm':np.zeros((36,10),dtype='float32')}
    world.arm_actuators=np.r_[np.arange(12,18),np.arange(30,36)]
    def gains(kp,kd,leg_kp,leg_kd):
        ids=world.arm_actuators
        world.parameter_host['actuator_gainprm'][ids,0]=kp
        world.parameter_host['actuator_biasprm'][ids,1]=-kp
        world.parameter_host['actuator_biasprm'][ids,2]=-kd
        world.leg_stiffness_host=np.array(leg_kp);world.leg_damping_host=np.array(leg_kd)
    world.set_gains=gains;gains(np.full(12,175,dtype='float32'),np.full(12,28,dtype='float32'),
        np.full((2,12),22,dtype='float32'),np.full((2,12),.6,dtype='float32'))
    world.set_local_wrench=lambda value:setattr(world,'local_host',value.copy())
    env.mirror_gains=lambda *args:None
    env.property_rng=np.random.default_rng(81);env.reset_gain_events=3;env.startup_properties={'payload_mass_kg':1.7}
    terms=[{'name':'payload','body_ids':[1],'interval':[5.,10.],'force_range':[1.,1.],'torque_range':[0.,0.]}]
    env.wrench_events=IntervalWrenchEvents(54,terms,seed=8)
    env.wrench_events.time_left[0]=np.float32(.03)
    env.wrench_events.advance(.02);env.wrench_events.advance(.02)
    world.local_host=env.wrench_events.local.copy()
    world.names['xfrc_applied']='xfrc_applied';world.state['xfrc_applied']=np.zeros((54,6),dtype='float32')
    world.program=SimpleNamespace(input_slots=[np.broadcast_to(np.eye(3,dtype='float32'),(54,3,3)).copy(),np.zeros((54,6),dtype='float32')])
    world.ttnn=SimpleNamespace(to_torch=lambda v:SimpleNamespace(numpy=lambda:v))
    path=tmp_path/'checkpoint.npz';checkpoint.save(path,env,[0,0],0,report)
    expected_property_rng=env.property_rng.random(5)
    with pytest.raises(ValueError,match='profile changed'):checkpoint.load(path,tmp_path)
    metadata,values=checkpoint.load(path,tmp_path,physics_profile=PROFILE)
    env.wrench_events.reset();world.local_host.fill(0)
    gains(np.full(12,200,dtype='float32'),np.full(12,25,dtype='float32'),np.ones((2,12)),np.ones((2,12)))
    checkpoint.restore(env,metadata,values)
    np.testing.assert_array_equal(world.leg_stiffness_host,np.full((2,12),22,dtype='float32'))
    np.testing.assert_array_equal(world.parameter_host['actuator_gainprm'][world.arm_actuators,0],np.full(12,175))
    np.testing.assert_array_equal(env.property_rng.random(5),expected_property_rng)
    assert env.wrench_events.snapshot()==metadata['interval_events']
    # The new local force is pending for the next physics step. The previous
    # actual applied world force stays zero across checkpoint restoration.
    np.testing.assert_array_equal(world.local_host[1,:3],np.ones(3))
    assert not world.state['xfrc_applied'].any()
    world.parameter_host['body_mass'][1]=2
    with pytest.raises(ValueError,match='Startup mass/inertia changed'):checkpoint.restore(env,metadata,values)


def test_checkpoint_rejects_partial_controls_changed_contract_and_finished_episode(tmp_path,environment,monkeypatch):
    env,report=environment;path=tmp_path/'checkpoint.npz'
    env.world.steps=9
    with pytest.raises(ValueError,match='boundary'):checkpoint.save(path,env,[0,0],0,report)
    env.world.steps=8;checkpoint.save(path,env,[0,0],0,report)
    monkeypatch.setattr(checkpoint,'provenance',lambda directory:{'weights':'different'})
    with pytest.raises(ValueError,match='changed'):checkpoint.load(path,tmp_path)
    monkeypatch.setattr(checkpoint,'provenance',lambda directory:{'model':'known','weights':'original'})
    report['last']['terminated']=True;checkpoint.save(path,env,[0,0],0,report)
    with pytest.raises(ValueError,match='completed episode'):checkpoint.load(path,tmp_path)


def test_interrupted_checkpoint_write_preserves_previous_boundary(tmp_path,environment,monkeypatch):
    env,report=environment;path=tmp_path/'checkpoint.npz'
    checkpoint.save(path,env,[0,0],0,report);original=path.read_bytes()
    def fail(*args,**kwargs):raise OSError('simulated interrupted write')
    monkeypatch.setattr(np,'savez_compressed',fail)
    with pytest.raises(OSError):checkpoint.save(path,env,[0,0],0,report)
    assert path.read_bytes()==original and not list(tmp_path.glob('.checkpoint-*'))


def test_resume_rejects_contact_law_change_but_read_only_replay_can_inspect(tmp_path,environment):
    from .storage import write_json
    env,report=environment;path=tmp_path/'checkpoint.npz'
    checkpoint.save(path,env,[0,0],0,report)
    write_json(tmp_path/'contacts/box-box/contract-tt.json',{'manifold_policy':'unique-exact-points-v1'})
    with pytest.raises(ValueError,match='manifold policy changed'):checkpoint.load(path,tmp_path)
    metadata,_=checkpoint.load(path,tmp_path,allow_physics_change=True)
    assert metadata['physics_contract']['box_box_manifold']=='mjx-original'


def test_resume_cannot_silently_change_joint_speed_constraints(tmp_path,environment):
    env,report=environment;path=tmp_path/'checkpoint.npz'
    checkpoint.save(path,env,[0,0],0,report)
    with pytest.raises(ValueError,match='joint-speed limits changed'):
        checkpoint.load(path,tmp_path,velocity_limits=True)
    env.world.velocity_limits_enabled=True
    checkpoint.save(path,env,[0,0],0,report)
    metadata,_=checkpoint.load(path,tmp_path,velocity_limits=True)
    assert metadata['physics_contract']['joint_speed_limits']=='coupled-mass-metric-joint-speed-v1'
    with pytest.raises(ValueError,match='joint-speed limits changed'):checkpoint.load(path,tmp_path)


def test_coupled_endpoint_drive_cannot_continue_legacy_force_law(tmp_path,environment):
    env,report=environment;path=tmp_path/'checkpoint.npz';env.world.velocity_limits_enabled=True
    checkpoint.save(path,env,[0,0],0,report)
    with pytest.raises(ValueError,match='implicit drive changed'):
        checkpoint.load(path,tmp_path,velocity_limits=True,implicit_drives=True)
    env.world.coupled_drive_enabled=True;checkpoint.save(path,env,[0,0],0,report)
    checkpoint.load(path,tmp_path,velocity_limits=True,implicit_drives=True)
    with pytest.raises(ValueError,match='implicit drive changed'):checkpoint.load(path,tmp_path,velocity_limits=True)


def test_resume_requires_exact_learned_policy_and_restore_cannot_bypass_it(tmp_path,environment):
    env,report=environment;path=tmp_path/'checkpoint.npz'
    original={'kind':'decplm-live-upper-weights-v1','training_run':'actual-training',
              'checkpoint_sha256':'one','parameters_sha256':'one','graph_sha256':'validated'}
    env.world.policy_override=original
    checkpoint.save(path,env,[0,0],0,report)
    with pytest.raises(ValueError,match='Upper policy changed'):checkpoint.load(path,tmp_path)
    for field in ('training_run','checkpoint_sha256','parameters_sha256','graph_sha256'):
        changed={**original,field:'different'}
        with pytest.raises(ValueError,match='Upper policy changed'):
            checkpoint.load(path,tmp_path,policy_override=changed)
    metadata,values=checkpoint.load(path,tmp_path,policy_override=original)
    env.world.policy_override=None
    with pytest.raises(ValueError,match='different upper policy'):checkpoint.restore(env,metadata,values)
    env.world.policy_override=original;checkpoint.restore(env,metadata,values)
    env.world.policy_override=None;checkpoint.save(path,env,[0,0],0,report)
    with pytest.raises(ValueError,match='Upper policy changed'):
        checkpoint.load(path,tmp_path,policy_override=original)


def test_legacy_checkpoint_requires_matching_graph_to_infer_new_manifold(tmp_path,environment):
    import hashlib
    from .storage import write_json
    env,report=environment;path=tmp_path/'checkpoint.npz'
    checkpoint.save(path,env,[0,0],0,report)
    with np.load(path) as archive:values={key:archive[key].copy() for key in archive.files}
    metadata=json.loads(values['metadata'].tobytes());metadata['version']=1;metadata.pop('physics_contract')
    values['metadata']=np.frombuffer(json.dumps(metadata).encode(),dtype='uint8');np.savez(path,**values)
    write_json(tmp_path/'contacts/box-box/contract-tt.json',{'manifold_policy':'unique-exact-points-v1'})
    graph=tmp_path/'contacts/box-box/codegen/graph_0/main.py';graph.parent.mkdir(parents=True);graph.write_text('verified graph')
    with pytest.raises(ValueError,match='manifold policy changed'):checkpoint.load(path,tmp_path)
    write_json(tmp_path/'status.json',{'runtime':{'graphs_sha256':{'collision-g14':hashlib.sha256(graph.read_bytes()).hexdigest()}}})
    checkpoint.load(path,tmp_path)
    graph.write_text('different graph')
    with pytest.raises(ValueError,match='manifold policy changed'):checkpoint.load(path,tmp_path)


def test_checkpoint_cannot_infer_new_hull_geometry_from_box_graph(tmp_path,environment):
    import hashlib
    from .storage import write_json
    env,report=environment;path=tmp_path/'checkpoint.npz'
    checkpoint.save(path,env,[0,0],0,report)
    write_json(tmp_path/'convex-geometry-audit.json',{'policy':'full-vertex-convex-hull-v1'})
    with pytest.raises(ValueError,match='convex geometry changed'):checkpoint.load(path,tmp_path)
    checkpoint.load(path,tmp_path,allow_physics_change=True)
    with np.load(path) as archive:values={key:archive[key].copy() for key in archive.files}
    metadata=json.loads(values['metadata'].tobytes());metadata['version']=1;metadata.pop('physics_contract')
    values['metadata']=np.frombuffer(json.dumps(metadata).encode(),dtype='uint8');np.savez(path,**values)
    graph=tmp_path/'contacts/box-box/codegen/graph_0/main.py';graph.parent.mkdir(parents=True);graph.write_text('matching box graph')
    write_json(tmp_path/'status.json',{'runtime':{'graphs_sha256':{'collision-g14':hashlib.sha256(graph.read_bytes()).hexdigest()}}})
    with pytest.raises(ValueError,match='convex geometry changed'):checkpoint.load(path,tmp_path)
    checkpoint.save(path,env,[0,0],0,report)
    checkpoint.load(path,tmp_path)
