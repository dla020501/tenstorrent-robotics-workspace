"""Independent C geometry and task predicates for a committed native prefix.

Reads immutable per-control outputs while the actual worker continues. A prefix
never grants full-episode or original Isaac/PhysX equivalence credit.
"""
import argparse
import ast
from pathlib import Path
import re

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def snapshot(directory):
    """Use the status commit counter; trajectory may already contain next row."""
    directory=Path(directory);status=read_json(directory/'status.json',{})
    controls=int(status.get('controls',0))
    if controls<1:raise ValueError('No committed actual original TGS control')
    trajectory=read_json(directory/'trajectory.json',{})
    rows=[r for r in trajectory.get('samples',[]) if r['control']<=controls]
    if [r['control'] for r in rows]!=list(range(1,controls+1)):
        raise ValueError('Committed native TGS prefix has missing or repeated controls')
    positions=[];velocities=[];outputs={}
    for index,row in enumerate(rows,1):
        if row.get('file')!=f'control-{index:04d}.npz':raise ValueError('Unexpected native control output path')
        path=directory/row['file']
        if row.get('output_sha256')!=digest(path):raise ValueError('Native TGS control output changed')
        with np.load(path,allow_pickle=False) as a:
            if (a['qpos'].shape!=(57,) or a['qvel'].shape!=(54,) or a['actor'].shape!=(1,2,52)
                    or a['critic'].shape!=(1,2,104) or a['upper'].shape!=(1,2,9) or a['lower'].shape!=(1,2,12)):
                raise ValueError('Original complete-scene state/observation/action dimensions changed')
            if not all(np.isfinite(a[k]).all() for k in a.files):raise ValueError('Nonfinite native TGS task output')
            np.testing.assert_array_equal(a['contact_forces'][0],row['pad_box_force_newtons'])
            positions.append(a['qpos'].copy());velocities.append(a['qvel'].copy())
        outputs[row['file']]=row['output_sha256']
    return status,rows,np.stack(positions),np.stack(velocities),outputs


def run(identifier):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid original TGS run')
    directory=DATA/'decplm/rollouts'/identifier
    status,rows,positions,velocities,outputs=snapshot(directory)
    profile_source=Path(__file__).with_name('decplm_tgs_env.py')
    tree=ast.parse(profile_source.read_text())
    profile=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='PROFILE' for t in n.targets))
    from .decplm_task_metrics import SUCCESS_CONTRACT
    from .decplm_trajectory_audit import audit_samples,SUCCESS_FIELDS
    import mujoco
    if not (status.get('physics_profile')==profile and status.get('success_contract')==SUCCESS_CONTRACT
            and status.get('source_sha256')==digest(Path(__file__).with_name('decplm_tgs_task.py'))
            and status.get('physics_cpu_fallback') is False
            and status.get('runtime',{}).get('tgs_runtime',{}).get('physical_steps')==status['controls']*4):
        raise ValueError('Require complete current native TGS task source/profile and committed physical counters')
    model=mujoco.MjModel.from_binary_path(str(directory/'startup-properties.mjb'))
    result=audit_samples(model,rows,positions,velocities,status['origin_xy'],speed_limits=False)
    for field in SUCCESS_FIELDS:
        if result[field]!=status[field]:result['failures'].append('Committed native prefix predicate disagrees: '+field)
    result['max_errors']['speed_limit_excess_rad_s']=None
    result.update(passed=not result['failures'],state='checked',source_run=identifier,checked_at=now(),
        committed_controls=status['controls'],requested_controls=status['requested_controls'],
        complete_episode_verified=False,strict_all_joint_speed_bounds_verified=False,
        outputs_sha256=outputs,source_task_sha256=status['source_sha256'],audit_source_sha256=digest(__file__),
        model_sha256=digest(directory/'startup-properties.mjb'),
        scope='Independent C payload geometry and original success/retention predicates over every committed native control; native filtered force observations, live prefix only; no NPU mutation or SDK force-equivalence claim')
    write_json(directory/'live-trajectory-audit.json',result)
    if not result['passed']:raise AssertionError(result['failures'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    result=run(parser.parse_args().run)
    print(dict(passed=result['passed'],controls=result['controls'],max_errors=result['max_errors']))
