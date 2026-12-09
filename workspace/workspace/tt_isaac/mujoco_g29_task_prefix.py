"""Read-only CPU audit of an immutable committed prefix of a live NPU task."""
import argparse
from pathlib import Path
import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_task_run import checked_contract,directory


def run(identifier,controls=None):
    import mujoco
    from .decplm_control import functions
    from .decplm_replay_probe import BroadphaseOracle
    c=checked_contract(identifier);folder=directory(identifier);status=read_json(folder/'status.json',{})
    controls=int(status.get('controls',0)) if controls is None else controls
    if not 1<=controls<=status.get('controls',0):raise ValueError('Require committed original controls')
    status={**status,'controls':controls}
    prefix=folder/'prefix-audits'/f'controls-{controls:05d}';prefix.mkdir(parents=True,exist_ok=False)
    path=prefix/'audit.json'
    report=dict(state='running',passed=False,source_run=identifier,controls=status['controls'],physics_steps=0,
        contract_sha256=digest(folder/'task-contract.json'),failures=[],first_failures=[],task_success=False,
        scope='Committed-prefix CPU physical/control/policy/every-pair comparisons only; no full episode or task-success credit',prefix_only=True,
        auditor_sha256=digest(__file__))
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
    write_json(prefix/'manifest.json',manifest)
    np.savez(prefix/'comparison.npz',actual=np.array(actual_states),expected=np.array(expected_states))
    report.update(state='checked',passed=not any(bad.values()),counts=bad,maximum_errors=maxima,
        same_input_dynamics_verified=bad['physics']==0,original_policies_verified=bad['policy']==0,
        original_controller_verified=bad['controller']==0,all_original_broadphase_flags_exact=bad['broadphase']==0,
        manifest_sha256=digest(prefix/'manifest.json'),comparison_sha256=digest(prefix/'comparison.npz'),
        prefix_directory=str(prefix.relative_to(folder)),checked_at=now(),task_success=False,complete_requested_controls=False)
    write_json(path,report);write_json(folder/'mujoco-prefix-audit.json',report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);parser.add_argument('--controls',type=int)
    args=parser.parse_args();print(run(args.id,args.controls),flush=True)
