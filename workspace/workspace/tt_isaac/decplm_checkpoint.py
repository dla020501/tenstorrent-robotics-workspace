"""Atomic checkpoints of actually integrated NPU control boundaries."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .storage import ROOT,now,read_json

ENV_FIELDS=('episode_steps','elapsed','command','resample_time','contact_offsets','contact_rotations',
            'upper_actions','previous_upper','lower_actions','previous_contact_pos','previous_contact_quat',
            'previous_box_velocity','previous_zero_command','contact_forces')
PHYSICS_FIELDS=('time','qpos','qvel','ctrl','qacc','qacc_warmstart','qfrc_actuator','qfrc_constraint')
SUCCESS_FIELDS=('pinch_success','lift_success','move_success','task_success')


def physics_contract(directory,velocity_limits=False,implicit_drives=False):
    from .jax_manifold import POLICY as MANIFOLD_POLICY
    contract=read_json(directory/'contacts/box-box/contract-tt.json',{})
    geometry=read_json(directory/'convex-geometry-audit.json',{})
    from .jax_velocity_limits import POLICY as SPEED_POLICY
    from .jax_coupled_drive import POLICY as COUPLED_POLICY
    if implicit_drives and not velocity_limits:raise ValueError('Coupled implicit drives require authored speed bounds')
    return {'box_box_manifold':contract.get('manifold_policy','mjx-original'),
            'convex_geometry':geometry.get('policy','mjx-original'),
            'convex_manifold':MANIFOLD_POLICY if geometry.get('policy') else 'mjx-original',
            'joint_speed_limits':COUPLED_POLICY if implicit_drives else SPEED_POLICY if velocity_limits else 'none',
            'implicit_drive':COUPLED_POLICY if implicit_drives else 'legacy-clipped-implicit'}


def provenance(directory):
    paths={'model':directory/'scene-mjx.mjb','weights':directory/'policy-weights.npz',
           'npu_env':ROOT/'tt_isaac/decplm_env.py','observations':ROOT/'Decentralized-Pinch-Lift-Move/decplm_mujoco/env.py',
           'observation_math':ROOT/'Decentralized-Pinch-Lift-Move/decplm_mujoco/math_utils.py'}
    return {name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}


def save(path,env,origin,held,report):
    control=int(env.episode_steps[0])
    if env.world.steps!=control*4:raise ValueError('Checkpoint requires a completed original control boundary')
    metadata={'version':2,'source_run':report['id'],'control':control,'physics_steps':env.world.steps,
              'success_contract':report.get('success_contract','legacy-payload-root-height'),
              'physics_contract':physics_contract(env.world.directory,getattr(env.world,'velocity_limits_enabled',False),
                                                   getattr(env.world,'coupled_drive_enabled',False)),
              'physics_backend':'native-ttnn','physics_cpu_fallback':False,'provenance':provenance(env.world.directory),
              'rng_state':env.rng.bit_generator.state,'held_seconds':float(held),'origin_xy':np.asarray(origin).tolist(),
              'success':{key:bool(report[key]) for key in SUCCESS_FIELDS},'last':report.get('last'),
              'recorded_at':now(),'scope':'Resume an actual NPU trajectory; no scripted physical state'}
    metadata['policy_override']=getattr(env.world,'policy_override',None)
    values={'env.'+name:np.asarray(getattr(env,name)).copy() for name in ENV_FIELDS}
    values.update({'physics.'+name:value for name,value in env.world.read(PHYSICS_FIELDS).items()})
    values.update({'history.contact':np.asarray(list(env.contact_history[0]),dtype='float64').reshape(-1,2),
                   'history.self_collision':np.asarray(list(env.self_collision_history[0]),dtype=bool).reshape(-1,2)})
    from .decplm_property_checkpoint import capture
    capture(env,metadata,values)
    values['metadata']=np.frombuffer(json.dumps(metadata,allow_nan=False).encode(),dtype='uint8')
    path=Path(path);fd,temporary=tempfile.mkstemp(prefix='.checkpoint-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez_compressed(stream,**values);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return metadata


def load(path,directory,allow_physics_change=False,velocity_limits=False,implicit_drives=False,policy_override=None,physics_profile='nominal'):
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata'].tobytes())
        if metadata.get('version') not in (1,2,3) or metadata.get('physics_backend')!='native-ttnn' or metadata.get('physics_cpu_fallback') is not False:
            raise ValueError('Not an original native NPU checkpoint')
        if metadata.get('provenance')!=provenance(directory):raise ValueError('Checkpoint model, policy or observation contract changed')
        if metadata.get('policy_override')!=policy_override:
            raise ValueError('Upper policy changed; resume requires the same learned checkpoint, parameters and native graph')
        expected_physics=physics_contract(directory,velocity_limits,implicit_drives)
        saved_physics=metadata.get('physics_contract')
        if saved_physics is None:
            # Legacy checkpoints predate manifold tracking. A completed run's
            # exact current collision graph proves the policy; otherwise only
            # the original pre-cleanup contract can be inferred.
            report=read_json(Path(path).parent/'status.json',{})
            graph=directory/'contacts/box-box/codegen/graph_0/main.py'
            recorded_hash=report.get('runtime',{}).get('graphs_sha256',{}).get('collision-g14')
            matches=graph.is_file() and recorded_hash==hashlib.sha256(graph.read_bytes()).hexdigest()
            saved_physics={'box_box_manifold':expected_physics['box_box_manifold'] if matches else 'mjx-original'}
        # A box collision hash cannot certify mesh topology. Both v1 and early
        # v2 checkpoints used the original MJX hulls until explicitly recorded.
        saved_physics={**saved_physics,'convex_geometry':saved_physics.get('convex_geometry','mjx-original')}
        saved_physics.setdefault('convex_manifold','mjx-original')
        saved_physics.setdefault('joint_speed_limits','none')
        saved_physics.setdefault('implicit_drive','legacy-clipped-implicit')
        if not allow_physics_change and saved_physics!=expected_physics:
            raise ValueError('Checkpoint contact manifold policy changed, convex geometry changed, joint-speed limits changed or implicit drive changed; start a new task run')
        if metadata['control']*4!=metadata['physics_steps']:raise ValueError('Checkpoint is not a complete control boundary')
        if (metadata.get('last') or {}).get('terminated') or (metadata.get('last') or {}).get('truncated'):
            raise ValueError('A completed episode cannot be resumed')
        values={key:archive[key].copy() for key in archive.files if key!='metadata'}
    from .decplm_property_checkpoint import validate
    validate(metadata,values,physics_profile)
    for name in ENV_FIELDS:
        if 'env.'+name not in values:raise ValueError('Incomplete observation history: '+name)
    if int(values['env.episode_steps'][0])!=metadata['control']:raise ValueError('Checkpoint control counters disagree')
    for name in PHYSICS_FIELDS:
        value=values['physics.'+name]
        if not np.isfinite(value).all():raise ValueError('Non-finite checkpoint physics: '+name)
    return metadata,values


def restore(env,metadata,values):
    # Only stored, actually integrated NPU state is loaded. No CPU forward/step.
    if metadata.get('policy_override')!=getattr(env.world,'policy_override',None):
        raise ValueError('Cannot restore physical state with a different upper policy')
    from .decplm_property_checkpoint import restore_gains,restore_events
    restore_gains(env,metadata,values)
    env.world.reset(**{key:values['physics.'+key] for key in ('qpos','qvel','ctrl')})
    for name in PHYSICS_FIELDS:
        if name not in ('qpos','qvel','ctrl'):
            env.world.assign(env.world.names[name],env.world.upload(values['physics.'+name]))
    getattr(env.world,'base',env.world).steps=metadata['physics_steps']
    for name in ENV_FIELDS:
        target=getattr(env,name);value=values['env.'+name]
        if target.shape!=value.shape:raise ValueError('Checkpoint environment shape changed: '+name)
        target[:]=value
    for history,key in ((env.contact_history[0],'history.contact'),(env.self_collision_history[0],'history.self_collision')):
        history.clear();history.extend(value.copy() for value in values[key])
    env.rng.bit_generator.state=metadata['rng_state']
    restore_events(env,metadata,values)
    env._sync_state()
