"""Resolved defaults must preserve sampled model properties and native gates."""
from types import SimpleNamespace
import numpy as np
import pytest

from . import decplm_sdk_parameters as parameters
from . import decplm_sdk_tgs_world as world
from .decplm_parameter_world import digest
from .storage import write_json


@pytest.fixture
def sealed(tmp_path,monkeypatch):
    directory=tmp_path/'decplm/tgs-sdk-bindings';directory.mkdir(parents=True)
    arrays={key:np.ones(54,np.float32) for key in ('mass','linear_damping','angular_damping',
        'max_depenetration_velocity','max_linear_velocity','max_angular_velocity','cfm_scale','contact_slop')}
    arrays.update(contact_offset=np.ones(118,np.float32)*.001,rest_offset=np.zeros(118,np.float32),
        actor_requests=np.array([[16,1],[4,0],[4,0]],np.float32))
    np.savez(directory/'parameters.npz',**arrays);(directory/'scene.usdc').write_bytes(b'queried-scene')
    source=tmp_path/'input.usda';source.write_bytes(b'unchanged-original-input')
    query=parameters.Path(parameters.__file__).with_name('decplm_tgs_sdk_bindings.py')
    report=dict(passed=True,installed_cpu_sdk_parameter_query_verified=True,hard_cpu_only_verified=True,
        original_assets_unchanged=True,scene=dict(time_steps_per_second=200),bodies=[{} for _ in range(53)],articulations=[{},{}],
        native_model_mapping=dict(passed=True,collision_shapes=72,arrays_sha256=digest(directory/'parameters.npz'),
            body_mapping=[dict(body=i,body_name=f'body{i}') for i in range(1,54)],
            shape_mapping=[dict(geom=i,geom_name=f'geom{i}') for i in range(72)]),
        auto_contact_offset_formula=dict(passed=True,cases=[{} for _ in range(70)]),
        source_sha256=digest(query),scene_sha256=digest(directory/'scene.usdc'),inputs_sha256={str(source):digest(source)})
    write_json(directory/'reference.json',report);monkeypatch.setattr(parameters,'DATA',tmp_path)
    model=SimpleNamespace(nbody=54,ngeom=118,nv=54,opt=SimpleNamespace(timestep=.005),
        body=lambda i:SimpleNamespace(name=f'body{i}'),geom=lambda i:SimpleNamespace(name=f'geom{i}'),
        geom_contype=np.r_[np.ones(72,np.int32),np.zeros(46,np.int32)],geom_conaffinity=np.zeros(118,np.int32),
        body_mass=np.arange(54,dtype=float)+.123)
    return directory,source,model


def test_resolved_settings_cannot_replace_sampled_masses(sealed):
    _,_,model=sealed;before=model.body_mass.copy()
    _,_,arrays=parameters.checked(model)
    assert 'mass' not in arrays
    np.testing.assert_array_equal(model.body_mass,before)


@pytest.mark.parametrize('target',['parameters.npz','input'])
def test_changed_sdk_query_inputs_rejected(sealed,target):
    directory,source,_=sealed
    (source if target=='input' else directory/target).write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):parameters.checked()


def test_auto_offsets_cannot_use_a_different_timestep(sealed):
    _,_,model=sealed;model.opt.timestep=.01
    with pytest.raises(ValueError,match='source200Hz'):parameters.checked(model)


def test_full_model_collider_identity_is_required(sealed):
    _,_,model=sealed;model.geom=lambda i:SimpleNamespace(name='wrong-geometry')
    with pytest.raises(ValueError,match='collider identity'):parameters.checked(model)


def test_sdk_cpu_evidence_cannot_construct_native_world(sealed,monkeypatch,tmp_path):
    _,_,model=sealed;monkeypatch.setattr(world,'DATA',tmp_path)
    def forbidden(*args):raise AssertionError('Unverified profile reached existing physical constructor')
    monkeypatch.setattr(world.VariableTgsWorld,'__init__',forbidden)
    with pytest.raises(ValueError,match='actual native full-scene profile evidence'):
        world.SdkTgsWorld(None,model,None)
