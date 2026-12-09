"""Run variable-iteration native gates after the current original task exits.

Observes exact live process identities, then the same shared physical lock.
Never restarts or stops the predecessor and never retries a failed stage.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def process_live(pid,module,identifier=None):
    try:
        proc=Path(f'/proc/{int(pid)}')
        command=[part.decode() for part in (proc/'cmdline').read_bytes().split(b'\0') if part]
        if (proc/'stat').read_text().split()[2]=='Z':return False
        if not any(command[i:i+2]==['-m',module] for i in range(len(command)-1)):return False
        return identifier is None or any(command[i:i+2]==['--id',identifier] for i in range(len(command)-1))
    except (FileNotFoundError,ProcessLookupError):return False


def device_busy():
    with device_lock_path().open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(lock,fcntl.LOCK_UN)
        return False


def predecessor_state(worker_pid,controller_pid,identifier):
    return dict(worker_live=process_live(worker_pid,'tt_isaac.decplm_tgs_task',identifier),
        controller_live=process_live(controller_pid,'tt_isaac.decplm_tgs_task_followthrough',identifier),
        physical_device_lock_busy=device_busy())


def run(worker_pid,controller_pid,identifier):
    from . import decplm_tgs_variable_native as native
    directory,_,_,_=native.checked()
    path=directory/'followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous variable-iteration followthrough')
    report=dict(state='waiting',pid=os.getpid(),predecessor_run=identifier,predecessor_worker=worker_pid,
        predecessor_controller=controller_pid,started_at=now(),steps=[],
        native_adapter_sha256=digest(native.__file__),reference_sha256=digest(directory/'reference.json'),
        controller_sha256=digest(__file__),native_iteration_runtime_verified=False,
        complete_physx_tgs_verified=False,task_success=False)
    def save():write_json(path,{**report,'updated_at':now()})
    try:
        while True:
            report['predecessor']=predecessor_state(worker_pid,controller_pid,identifier)
            save()
            if not any(report['predecessor'].values()):break
            time.sleep(5)
        # Revalidate source closure after waiting, before either TT import or
        # device open. A changed candidate is a terminal failure, not a retry.
        native.checked()
        if (digest(native.__file__)!=report['native_adapter_sha256']
                or digest(directory/'reference.json')!=report['reference_sha256']):
            raise ValueError('Variable candidate changed while queued')
        for mode in ('export','run'):
            report['state']=mode
            log=directory/(mode+'.log')
            command=[str(Path(sys.executable)),'-m','tt_isaac.decplm_tgs_variable_native',mode]
            with log.open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                    'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            step=dict(mode=mode,pid=child.pid,state='running',log=str(log),command=command)
            report['steps'].append(step);save()
            while child.poll() is None:time.sleep(2)
            step.update(state='finished' if child.returncode==0 else 'failed',exit_code=child.returncode);save()
            if child.returncode:raise RuntimeError('Variable TGS '+mode+' failed; preserved '+str(log))
        result=read_json(directory/'native.json',{})
        if not (result.get('passed') and result.get('native_iteration_runtime_verified') and len(result.get('scene_cases',[]))==8):
            raise ValueError('Missing complete actual full-scene variable native proof')
        report.update(state='checked',native_iteration_runtime_verified=True,
            remaining='Continuous16/1 own-state native trajectory and original adaptive task; SDK recursive/batching/default binding and full training')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker-pid',type=int,required=True)
    parser.add_argument('--controller-pid',type=int,required=True);parser.add_argument('--id',required=True)
    args=parser.parse_args();run(args.worker_pid,args.controller_pid,args.id)
