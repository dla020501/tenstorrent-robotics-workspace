"""Audit saved NPU steps/policies against CPU without changing native state."""
import argparse
from pathlib import Path
import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_task_run import checked_contract,directory


def run(identifier):
    import mujoco
    from .decplm_control import functions
    from .decplm_replay_probe import BroadphaseOracle
    from .decplm_trajectory_audit import run as geometry_audit
    c=checked_contract(identifier);folder=directory(identifier);status=read_json(folder/'status.json',{})
    if status.get('state') not in {'finished','terminated','cancelled','failed'} or not status.get('controls'):
        raise ValueError('Require an actual stopped committed original-policy trajectory')
    path=folder/'mujoco-task-audit.json'
    if path.exists():raise FileExistsError('Preserve preceding original-policy audit')
    report=dict(state='running',passed=False,source_run=identifier,controls=status['controls'],physics_steps=0,
        contract_sha256=digest(folder/'task-contract.json'),failures=[],first_failures=[],task_success=False,
        scope='Same-input CPU physics/control, NumPy policies, every-pair native geometry, independent task predicates; no Isaac/PhysX equivalence')
    write_json(path,report)
    root=DATA/'decplm';model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));data=mujoco.MjData(model)
    oracle=BroadphaseOracle(root);references={part:functions(part)[1] for part in ('high','low','controller')}
    maxima=dict(qpos=0.,qvel=0.,upper=0.,lower=0.,controller=0.,constraint_force_diagnostic=0.,clock_roundoff_seconds=0.)
    manifest={};actual_states=[];expected_states=[];bad=dict(physics=0,policy=0,controller=0,broadphase=0)
    def failure(kind,step):
        bad[kind]+=1
        if len(report['first_failures'])<12:report['first_failures'].append(dict(kind=kind,step=step))
    for control in range(1,status['controls']+1):
        file=folder/f'policy-{control:05d}.npz';manifest[str(file.relative_to(folder))]=digest(file)
        with np.load(file) as p:
            upper=p['upper_output'].astype('float32');lower=p['lower_output'].astype('float32')
            for name in ('upper','lower'):
                actual=p[name+'_output'];expected=references['high' if name=='upper' else 'low'](p[name+'_input'].astype('float32'))
                maxima[name]=max(maxima[name],float(abs(actual-expected).max()))
                if not np.allclose(actual,expected,rtol=1e-4,atol=1e-4):failure('policy',control)
            for offset in range(4):
                step=(control-1)*4+offset+1;name=f'step-{step:05d}.npz';file=folder/'physics'/name
                if str(p['step_files'][offset])!=name or str(p['step_sha256'][offset])!=digest(file):raise ValueError('Native per-control physics manifest changed')
                manifest[str(file.relative_to(folder))]=digest(file)
                with np.load(file) as x:
                    expected_ctrl=references['controller'](x['before_qpos'],x['before_qvel'],upper,lower)
                    maxima['controller']=max(maxima['controller'],float(abs(x['after_ctrl']-expected_ctrl).max()))
                    if not np.allclose(x['after_ctrl'],expected_ctrl,rtol=1e-4,atol=1e-4):failure('controller',step)
                    expected_flags=oracle.evaluate(x['after_geom_xpos'],x['after_geom_xmat'])
                    if not all(np.array_equal(x[key],v) for key,v in zip(('pairs','groups'),expected_flags)):failure('broadphase',step)
                    mujoco.mj_resetData(model,data);data.qpos[:]=x['before_qpos'];data.qvel[:]=x['before_qvel']
                    data.ctrl[:]=x['after_ctrl'];data.time=float(x['before_time']);mujoco.mj_step(model,data)
                    q=float(abs(x['after_qpos']-data.qpos).max());v=float(abs(x['after_qvel']-data.qvel).max())
                    maxima['qpos']=max(maxima['qpos'],q);maxima['qvel']=max(maxima['qvel'],v)
                    maxima['constraint_force_diagnostic']=max(maxima['constraint_force_diagnostic'],float(abs(x['after_qfrc_constraint']-data.qfrc_constraint).max()))
                    # Verify the actual FP32 accumulator equation exactly. A
                    # double CPU addition has a different ULP after long runs.
                    expected_clock=np.float32(np.float32(x['before_time'])+np.float32(model.opt.timestep))
                    maxima['clock_roundoff_seconds']=max(maxima['clock_roundoff_seconds'],abs(float(x['after_time'])-data.time))
                    if q>=1e-4 or v>=1e-3 or not np.array_equal(x['after_time'],expected_clock):failure('physics',step)
                    actual_states.append(np.r_[x['after_qpos'],x['after_qvel']]);expected_states.append(np.r_[data.qpos,data.qvel])
                    report['physics_steps']=step
    geometry=geometry_audit(root,identifier)
    manifest.update({name:digest(folder/name) for name in ('checkpoint.npz','states.npz','worker.log')})
    write_json(folder/'record-manifest.json',manifest)
    np.savez(folder/'cpu-physics-comparison.npz',actual=np.array(actual_states),expected=np.array(expected_states))
    passed=not any(bad.values()) and geometry['passed']
    report.update(state='checked',passed=passed,counts=bad,maximum_errors=maxima,
        geometry_audit_passed=geometry['passed'],same_input_dynamics_verified=bad['physics']==0,
        original_policies_verified=bad['policy']==0,original_controller_verified=bad['controller']==0,
        all_original_broadphase_flags_exact=bad['broadphase']==0,
        complete_requested_controls=status['controls']==c['requested_controls'],
        recorded_task_predicates={k:geometry[k] for k in ('pinch_success','lift_success','move_success','task_success')},
        original_task_success_verified=bool(passed and geometry['task_success'] and geometry['lift_retained_to_episode_end']
            and status['controls']==c['requested_controls']),
        manifest_sha256=digest(folder/'record-manifest.json'),comparison_sha256=digest(folder/'cpu-physics-comparison.npz'),
        geometry_audit_sha256=digest(folder/'trajectory-audit.json'),checked_at=now())
    write_json(path,report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);args=parser.parse_args()
    try:result=run(args.id)
    except Exception as error:
        path=directory(args.id)/'mujoco-task-audit.json'
        write_json(path,{**read_json(path,{}),'state':'failed','passed':False,'error':f'{type(error).__name__}: {error}','checked_at':now()})
        raise
    print(result,flush=True);raise SystemExit(0 if result['passed'] else 1)
