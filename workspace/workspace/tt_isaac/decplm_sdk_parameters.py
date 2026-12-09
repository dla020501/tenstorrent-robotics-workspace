"""Load source-closed installed-SDK settings without replacing sampled masses."""
from pathlib import Path
import numpy as np

from .storage import DATA,read_json
from .decplm_parameter_world import digest


def checked(model=None):
    directory=DATA/'decplm/tgs-sdk-bindings';report=read_json(directory/'reference.json',{})
    mapping=report.get('native_model_mapping',{})
    if not (report.get('passed') and report.get('installed_cpu_sdk_parameter_query_verified')
            and report.get('hard_cpu_only_verified') and report.get('original_assets_unchanged')
            and report.get('scene',{}).get('time_steps_per_second')==200
            and len(report.get('bodies',[]))==53 and len(report.get('articulations',[]))==2
            and mapping.get('passed') and mapping.get('collision_shapes')==72
            and len(mapping.get('body_mapping',[]))==53 and len(mapping.get('shape_mapping',[]))==72
            and report.get('auto_contact_offset_formula',{}).get('passed')
            and len(report.get('auto_contact_offset_formula',{}).get('cases',[]))==70):
        raise ValueError('Require complete source200Hz actual SDK settings query')
    source=Path(__file__).with_name('decplm_tgs_sdk_bindings.py')
    if digest(source)!=report.get('source_sha256'):raise ValueError('SDK settings query source changed')
    if digest(directory/'parameters.npz')!=mapping.get('arrays_sha256'):raise ValueError('Resolved SDK parameter arrays changed')
    if digest(directory/'scene.usdc')!=report.get('scene_sha256'):raise ValueError('Queried original USD scene changed')
    for name,sha in report.get('inputs_sha256',{}).items():
        if not Path(name).is_file() or digest(name)!=sha:raise ValueError('Queried SDK/source input changed: '+name)
    with np.load(directory/'parameters.npz') as archive:arrays={k:archive[k].copy() for k in archive.files if k!='mass'}
    for key in ('linear_damping','angular_damping','max_depenetration_velocity','max_linear_velocity',
            'max_angular_velocity','cfm_scale','contact_slop'):
        if arrays[key].shape!=(54,) or not np.isfinite(arrays[key]).all():raise ValueError('Invalid original body settings '+key)
    if (arrays['contact_offset'].shape!=(118,) or arrays['rest_offset'].shape!=(118,)
            or not np.isfinite(arrays['contact_offset']).all() or not np.isfinite(arrays['rest_offset']).all()
            or not np.array_equal(arrays['actor_requests'],[[16,1],[4,0],[4,0]])):
        raise ValueError('Invalid original shape/iteration settings')
    if model is not None:
        if (model.nbody,model.ngeom,model.nv)!=(54,118,54):raise ValueError('Require complete original scene topology')
        if abs(float(model.opt.timestep)-.005)>1e-12:raise ValueError('Resolved auto offsets require the source200Hz timestep')
        for entry in mapping['body_mapping']:
            if model.body(entry['body']).name!=entry['body_name']:raise ValueError('Original body identity changed')
        for entry in mapping['shape_mapping']:
            if model.geom(entry['geom']).name!=entry['geom_name']:raise ValueError('Original collider identity changed')
        np.testing.assert_array_equal(sorted(e['geom'] for e in mapping['shape_mapping']),
            np.flatnonzero(model.geom_contype|model.geom_conaffinity))
    return directory,report,arrays


def body_parameters(arrays):
    return np.c_[arrays['cfm_scale'],arrays['max_depenetration_velocity'],arrays['contact_slop']].astype(np.float32)


def payload_settings(model,arrays):
    body=model.body('payload').id
    # Force/gravity integration is already done by the native full-model free
    # stage. The original source helper is invoked here for damping/caps only.
    return np.array([float(model.opt.timestep),arrays['linear_damping'][body],arrays['angular_damping'][body],
        1.,arrays['max_linear_velocity'][body]**2,arrays['max_angular_velocity'][body]**2,1.],np.float32)
