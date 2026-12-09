"""Physical property/event identity and buffers for complete control checkpoints."""
from pathlib import Path

import numpy as np

from .decplm_parameter_world import digest

PROFILE='mass-gains-events'


def source_identity():
    return {name:digest(Path(__file__).with_name(name)) for name in (
        'decplm_parameter_env.py','decplm_parameter_world.py','decplm_wrench_env.py',
        'decplm_interval_events.py','decplm_wrench_runtime.py','decplm_property_checkpoint.py')}


def capture(env,metadata,values):
    profile=getattr(env,'physics_profile','nominal')
    metadata['physics_profile']=profile
    if profile=='nominal':
        if hasattr(env.world,'parameter_host'):raise ValueError('Mutable physical state requires an explicit property checkpoint profile')
        return
    if profile!=PROFILE:raise ValueError('Unknown physical checkpoint profile')
    metadata.update(version=3,property_source_identity=source_identity(),
        property_rng_state=env.property_rng.bit_generator.state,startup_properties=env.startup_properties,
        reset_gain_events=env.reset_gain_events,interval_events=env.wrench_events.snapshot())
    for name,value in env.world.parameter_host.items():values['property.'+name]=value.copy()
    values.update({'property.leg_stiffness':env.world.leg_stiffness_host.copy(),
        'property.leg_damping':env.world.leg_damping_host.copy(),
        'property.local_wrench':env.world.local_host.copy(),
        'physics.xfrc_applied':env.world.read(('xfrc_applied',))['xfrc_applied']})
    values['physics.wrench_body_xmat']=env.world.ttnn.to_torch(env.world.program.input_slots[0]).numpy().copy()
    values['physics.wrench_local_input']=env.world.ttnn.to_torch(env.world.program.input_slots[1]).numpy().copy()


def validate(metadata,values,profile):
    if metadata.get('physics_profile','nominal')!=profile:
        raise ValueError('Physical property/event profile changed; start a fresh task')
    if profile=='nominal':return
    if profile!=PROFILE or metadata.get('version')!=3 or metadata.get('property_source_identity')!=source_identity():
        raise ValueError('Physical property/event source identity changed')
    from .decplm_parameter_core import FIELDS
    for name in [*FIELDS,'leg_stiffness','leg_damping','local_wrench']:
        value=values.get('property.'+name)
        if value is None or not np.isfinite(value).all():raise ValueError('Incomplete physical property buffer: '+name)
    local=values['property.local_wrench']
    if local.shape!=(54,6) or np.any(local[0]) or not np.array_equal(local,np.asarray(metadata['interval_events']['local_wrench'],dtype='float32')):
        raise ValueError('Checkpoint persistent force buffer disagrees with event state')
    applied=values.get('physics.xfrc_applied')
    if applied is None or applied.shape!=(54,6) or not np.isfinite(applied).all():raise ValueError('Incomplete applied-force checkpoint')
    for name,shape in (('physics.wrench_body_xmat',(54,3,3)),('physics.wrench_local_input',(54,6))):
        value=values.get(name)
        if value is None or value.shape!=shape or not np.isfinite(value).all():raise ValueError('Incomplete native force-input checkpoint')


def restore_gains(env,metadata,values):
    profile=getattr(env,'physics_profile','nominal');validate(metadata,values,profile)
    if profile=='nominal':return
    world=env.world
    for name,current in world.parameter_host.items():
        if name not in ('actuator_gainprm','actuator_biasprm') and not np.array_equal(current,values['property.'+name]):
            raise ValueError('Startup mass/inertia changed; reconstruct the original asset before resume')
    gain=values['property.actuator_gainprm'];bias=values['property.actuator_biasprm'];ids=world.arm_actuators
    if gain.shape!=world.parameter_host['actuator_gainprm'].shape or bias.shape!=world.parameter_host['actuator_biasprm'].shape:
        raise ValueError('Physical actuator checkpoint layout changed')
    world.set_gains(gain[ids,0],-bias[ids,2],values['property.leg_stiffness'],values['property.leg_damping'])
    for name in ('actuator_gainprm','actuator_biasprm'):
        if not np.array_equal(world.parameter_host[name],values['property.'+name]):raise ValueError('Unsupported actuator parameter change')
    env.mirror_gains(gain[ids,0],-bias[ids,2])


def restore_events(env,metadata,values):
    if metadata.get('physics_profile','nominal')=='nominal':return
    env.property_rng.bit_generator.state=metadata['property_rng_state']
    env.reset_gain_events=metadata['reset_gain_events']
    env.wrench_events.restore(metadata['interval_events'])
    env.world.set_local_wrench(values['property.local_wrench'])
    env.world.assign(env.world.names['xfrc_applied'],env.world.upload(values['physics.xfrc_applied']))
