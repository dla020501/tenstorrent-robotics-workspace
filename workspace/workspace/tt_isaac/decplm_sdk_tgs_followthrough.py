"""Queue SDK-settings native validation behind the actual variable-count owner.

Does not preempt, restart, retry or use any additional physical device. A missing
or failed predecessor cannot count as proof that its native gates passed.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_tgs_variable_followthrough import process_live,device_busy


def predecessor_state(pid):
    path=DATA/'decplm/tgs-variable-frame/followthrough.json'
    result=read_json(path,{})
    if result.get('pid')!=pid:raise ValueError('SDK-profile predecessor identity changed')
    return dict(supervisor_live=process_live(pid,'tt_isaac.decplm_tgs_variable_followthrough'),
        physical_device_lock_busy=device_busy(),state=result.get('state'))


def require_predecessor(pid):
    result=read_json(DATA/'decplm/tgs-variable-frame/followthrough.json',{})
    if not (result.get('pid')==pid and result.get('state')=='checked'
            and result.get('native_iteration_runtime_verified')
            and len(result.get('steps',[]))==2
            and all(s.get('state')=='finished' and s.get('exit_code')==0 for s in result['steps'])
            and [s.get('mode') for s in result['steps']]==['export','run']):
        raise ValueError('SDK-profile requires successfully completed actual variable native predecessor')
    from .decplm_tgs_variable_world import checked_native
    checked_native()


def run(variable_pid):
    from . import decplm_sdk_tgs_native as native
    directory,*_=native.checked_cpu();native.checked_preflight()
    path=directory/'followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous SDK-profile followthrough')
    report=dict(state='waiting',pid=os.getpid(),started_at=now(),steps=[],
        predecessor_supervisor=variable_pid,candidate=native.source_fingerprint(),
        variable_supervisor_sha256=digest(Path(__file__).with_name('decplm_tgs_variable_followthrough.py')),
        preflight_sha256=digest(directory/'preflight.json'),controller_sha256=digest(__file__),
        native_parameter_integration_verified=False,continuous_sdk_profile_verified=False,
        complete_physx_tgs_verified=False,task_success=False)
    def save():write_json(path,{**report,'updated_at':now()})
    try:
        while True:
            report['predecessor']=predecessor_state(variable_pid);save()
            if not report['predecessor']['supervisor_live']:
                # A held physical lock by itself does not make a failed
                # predecessor successful. Check its terminal evidence first.
                require_predecessor(variable_pid)
                if not report['predecessor']['physical_device_lock_busy']:break
            time.sleep(5)
        native.checked();native.checked_preflight()
        if (native.source_fingerprint()!=report['candidate']
                or digest(directory/'preflight.json')!=report['preflight_sha256']
                or digest(Path(__file__).with_name('decplm_tgs_variable_followthrough.py'))!=report['variable_supervisor_sha256']):
            raise ValueError('SDK-profile source or predecessor changed while queued')
        for mode in ('export','run'):
            report['state']=mode;log=directory/(mode+'.log')
            command=[str(Path(sys.executable)),'-m','tt_isaac.decplm_sdk_tgs_native',mode]
            with log.open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                    'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            step=dict(mode=mode,pid=child.pid,state='running',log=str(log),command=command)
            report['steps'].append(step);save()
            while child.poll() is None:time.sleep(2)
            step.update(state='finished' if child.returncode==0 else 'failed',exit_code=child.returncode);save()
            if child.returncode:raise RuntimeError('SDK-profile '+mode+' failed; preserved '+str(log))
        import mujoco
        from .decplm_sdk_tgs_world import checked_native
        model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/interval-wrenches/connected/properties.mjb'))
        checked_native(model)
        report.update(state='checked',native_parameter_integration_verified=True,
            remaining='New continuous own-state SDK-settings trajectory/replay, original adaptive task success, original Kit and recursive articulation fidelity, randomized/batched training/evaluation')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variable-pid',type=int,required=True)
    args=parser.parse_args();run(args.variable_pid)
