"""Read-only interval timing, persistent buffers and native force-frame audit."""
import argparse
import json

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_interval_events import IntervalWrenchEvents,specification
from .decplm_property_checkpoint import validate,PROFILE


def run(identifier):
    import mujoco
    directory=DATA/'decplm/rollouts'/identifier;status=read_json(directory/'status.json',{})
    if status.get('execution_configuration',{}).get('physics_profile')!=PROFILE:
        raise ValueError('Require the actual mass/gain/interval full-task profile')
    model_path=directory/'startup-properties.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path));data=mujoco.MjData(model)
    events=IntervalWrenchEvents(model.nbody,specification(model),seed=np.random.SeedSequence([42,8123]))
    controls=int(status.get('controls',0))
    if controls<1:raise ValueError('Require actual saved native control boundaries')
    report={'state':'checking','passed':False,'source_run':identifier,'controls':0,'event_execution_verified':False,
        'full_evaluation_verified':False,'task_success':False,'original_domain_randomization_verified':False,
        'property_model_sha256':digest(model_path),'audit_source_sha256':digest(__file__),
        'maximum_body_rotation_error':0.,'maximum_world_wrench_error':0.,'samples':[],
        'scope':'Read-only control-boundary event/RNG/buffer replay, actual native force inputs and independently reconstructed pre-substep C body frames; no force solve or PhysX equivalence'}
    path=directory/'interval-event-audit.json'
    try:
        for control in range(1,controls+1):
            boundary=directory/f'boundaries/control-{control}.npz'
            if not boundary.exists():raise ValueError('Missing actual native boundary '+str(control))
            with np.load(boundary,allow_pickle=False) as archive:
                metadata=json.loads(archive['metadata'].tobytes());values={k:archive[k].copy() for k in archive.files if k!='metadata'}
            validate(metadata,values,PROFILE)
            if metadata['control']!=control or metadata['physics_steps']!=control*4 or metadata['source_run']!=identifier:
                raise ValueError('Native boundary counters/owner changed')
            # Forces sampled at the end of this control first act in the next.
            np.testing.assert_array_equal(values['physics.wrench_local_input'],events.local)
            qpos=values['physics.qpos'].astype('float64').copy();qvel=values['physics.qvel'].astype('float64')
            mujoco.mj_integratePos(model,qpos,qvel,-model.opt.timestep)
            data.qpos[:]=qpos;data.qvel[:]=qvel;mujoco.mj_forward(model,data)
            frame=values['physics.wrench_body_xmat'];expected_frame=data.xmat.reshape(-1,3,3)
            np.testing.assert_allclose(frame,expected_frame,rtol=1e-4,atol=1e-4)
            local=values['physics.wrench_local_input']
            expected=np.concatenate((np.einsum('nij,nj->ni',frame.astype('float64'),local[:,:3]),
                                     np.einsum('nij,nj->ni',frame.astype('float64'),local[:,3:])),axis=1)
            np.testing.assert_allclose(values['physics.xfrc_applied'],expected,rtol=1e-5,atol=1e-6)
            emitted=events.advance(.02)
            if metadata['interval_events']!=events.snapshot():raise ValueError('Actual event timer/RNG/force history differs at '+str(control))
            np.testing.assert_array_equal(values['property.local_wrench'],events.local)
            report['maximum_body_rotation_error']=max(report['maximum_body_rotation_error'],float(abs(frame-expected_frame).max()))
            report['maximum_world_wrench_error']=max(report['maximum_world_wrench_error'],float(abs(values['physics.xfrc_applied']-expected).max()))
            report['samples'].append({'control':control,'passed':True,'events':emitted,'sha256':digest(boundary)})
            report['controls']=control
        expected_terms={term['name'] for term in events.terms};actual_terms={event['term'] for event in events.events}
        full=(status.get('state')=='finished' and controls==status.get('requested_controls')==750
            and status.get('completed_physics_steps')==3000
            and status.get('runtime',{}).get('external_wrenches',{}).get('transport_calls')==3000
            and expected_terms==actual_terms)
        report.update(state='checked',passed=True,full_evaluation_verified=full,event_execution_verified=full,
            actual_events=events.events,all_original_wrench_terms_observed=expected_terms==actual_terms)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();run(args.run)
