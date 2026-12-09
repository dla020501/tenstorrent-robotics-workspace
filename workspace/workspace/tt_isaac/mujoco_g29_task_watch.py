"""Audit committed native prefixes on CPU without interrupting the task."""
import argparse
import os
import subprocess
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_task_status import live
from .mujoco_g29_task_run import directory


def run(identifier):
    folder=directory(identifier);path=folder/'mujoco-prefix-watch.json'
    if path.exists():raise FileExistsError('Preserve previous prefix observer')
    report=dict(state='watching',pid=os.getpid(),id=identifier,steps=[],started_at=now(),
        source_sha256=digest(__file__),physics_cpu_fallback=False,task_success=False,readonly_cpu_observer=True)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        while True:
            status=read_json(folder/'status.json',{});previous=read_json(folder/'mujoco-prefix-audit.json',{})
            native=live(status.get('pid'),'tt_isaac.mujoco_g29_task_rollout',identifier)
            supervisor=read_json(folder/'mujoco-followthrough.json',read_json(folder/'launch.json',{}))
            pending=live(supervisor.get('pid'),'tt_isaac.mujoco_g29_task_run',identifier)
            count=int(status.get('controls',0));target=(count//50)*50 if native else count
            if target>previous.get('controls',0):
                command=[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.mujoco_g29_task_prefix','--id',identifier,'--controls',str(target)]
                with (folder/f'prefix-{target:05d}-watch.log').open('x') as stream:
                    child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'JAX_PLATFORMS':'cpu',
                        'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
                item=dict(controls=target,pid=child.pid,state='running');report['steps'].append(item);save()
                while child.poll() is None:time.sleep(1)
                value=read_json(folder/'mujoco-prefix-audit.json',{})
                item.update(exit_code=child.returncode,state='checked' if child.returncode==0 and value.get('passed') else 'failed');save()
                if item['state']=='failed':
                    report.update(state='prefix-failed',controls=target,reason='Committed prefix audit failed; native task remains untouched');break
            if not native and not pending:
                report.update(state='observed-terminal',controls=count);break
            time.sleep(2)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);run(parser.parse_args().id)
