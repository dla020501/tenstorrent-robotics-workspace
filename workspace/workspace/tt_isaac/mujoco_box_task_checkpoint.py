"""Write new MuJoCo task checkpoints with explicit backend/source identity."""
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
    from .mujoco_box_task_env import PROFILE
    metadata['physics_contract']['mujoco_backend']=PROFILE
    metadata['physics_contract'].update(box_box_manifold='MuJoCo-C3.3.2-full50',plane_box_manifold='MuJoCo-C3.3.2-full4',mesh_groups=['g29','g30','g31'],box_mesh_groups=['g15','g21'],ground_solver_rows=246,mesh_policy='MuJoCo-C3.3.2-native-CCD-single-contact-original-hillclimb-graph',model_parameter_dtype='float32',collision_internal_dtype='device-software-float64',solver_contact_slots=8316,full_contact_slots=12495)
    metadata['provenance']['mujoco_box_task_env']=hashlib.sha256((ROOT/'tt_isaac/mujoco_box_task_env.py').read_bytes()).hexdigest()
    metadata['checkpoint_resume_supported']=False
    metadata['task_contract_sha256']=hashlib.sha256((Path(path).parent/'task-contract.json').read_bytes()).hexdigest()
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

