"""Reconstruct the effective old implicit motor force from real native arrays."""
import argparse
import hashlib
import re

import numpy as np

from .storage import DATA,read_json,write_json,now


def run(identifier):
    import mujoco
    from .jax_implicit_drive import specification
    root=DATA/'decplm';directory=root/'failure-probe'/identifier
    native=read_json(directory/'native.json',{})
    if native.get('state')!='recorded':raise ValueError('Actual native physics evidence is not complete')
    m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));spec=specification(m)
    # Actual authored nominal model has no additional passive damping term.
    if np.any(m.dof_damping):raise ValueError('Reconstruct the additional passive damping before auditing this model')
    diagonal=np.zeros(m.nv);diagonal[spec['dofs']]=spec['damping']
    report={'source_run':identifier,'checked_at':now(),'task_success':False,'cases':[],
            'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
            'scope':'Offline reconstruction from actual native mass/smooth/contact forces and the installed implicit derivative. Excludes the separately applied joint-speed constraint impulse; never supplies runtime forces',
            'instantaneous_force_clamp_does_not_bound_implicit_endpoint':True}
    for step in native['steps']:
        saved=np.load(directory/step['file'])
        velocity=saved['before.qvel'].astype('float64')
        mass=saved['qM'].astype('float64');force=saved['qfrc_smooth'].astype('float64')+saved['newton.output.2'].astype('float64')
        acceleration=np.linalg.solve(mass+m.opt.timestep*np.diag(diagonal),force)
        if 'qfrc_actuator' in saved:
            instantaneous=saved['qfrc_actuator'][spec['dofs']].astype('float64')
        else:
            q=saved['before.qpos'][spec['positions']];target=saved['ctrl'][spec['actuators']]
            raw=spec['stiffness']*(target-q)-spec['damping']*velocity[spec['dofs']]
            instantaneous=np.clip(raw,-spec['maximum'],spec['maximum'])
        effective=instantaneous-spec['damping']*m.opt.timestep*acceleration[spec['dofs']]
        report['cases'].append({'step':step['step'],'max_instantaneous_motor_torque_Nm':float(abs(instantaneous).max()),
                 'max_effective_implicit_motor_torque_Nm':float(abs(effective).max()),
                 'dofs_exceeding_authored_effective_limit':int(np.count_nonzero(abs(effective)>spec['maximum']+1e-4)),
                 'effective_motor_torques_Nm':effective.tolist()})
    report['maximum_effective_motor_torque_Nm']=max(c['max_effective_implicit_motor_torque_Nm'] for c in report['cases'])
    write_json(directory/'effective-implicit-drive-audit.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.run):parser.error('Invalid native run')
    import json
    print(json.dumps(run(args.run),ensure_ascii=False))
