"""Monotonic read-only CPU prefix observer; reuse completed immutable audits.

The original publisher alias can be overwritten by a shorter concurrent audit.
Always select the longest source/raw-closed immutable audit, independently of
that alias. Never rerun or overwrite a completed audit or touch native state.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_box_task_status import live
from .mujoco_box_task_run import checked_contract,directory


def latest(folder,committed):
    folder=Path(folder);contract_sha=digest(folder/'task-contract.json');auditor=digest(ROOT/'tt_isaac/mujoco_box_task_prefix.py')
    records=[]
    for path in (folder/'prefix-audits').glob('controls-*/audit.json'):
        r=read_json(path,{})
        if r.get('state')!='checked' or not isinstance(r.get('controls'),int) or not 1<=r['controls']<=committed:continue
        if r.get('contract_sha256')!=contract_sha or r.get('auditor_sha256')!=auditor or r.get('prefix_only') is not True:continue
        if r.get('prefix_directory')!=str(path.parent.relative_to(folder)):continue
        manifest=path.parent/'manifest.json';comparison=path.parent/'comparison.npz'
        if not manifest.is_file() or not comparison.is_file() or digest(manifest)!=r.get('manifest_sha256') or digest(comparison)!=r.get('comparison_sha256'):continue
        expected={f'policy-{n:05d}.npz' for n in range(1,r['controls']+1)}
        expected.update(f'physics/step-{n:05d}.npz' for n in range(1,r['controls']*4+1))
        files=read_json(manifest,{})
        if set(files)!=expected:continue
        if any(Path(name).is_absolute() or '..' in Path(name).parts or not (folder/name).is_file() or digest(folder/name)!=sha for name,sha in files.items()):continue
        records.append(r)
    return max(records,key=lambda r:r['controls']) if records else None


def run(identifier):
    checked_contract(identifier);folder=directory(identifier);path=folder/'mujoco-prefix-watch-v2.json'
    if path.exists():raise FileExistsError('Preserve previous monotonic CPU observer')
    old=read_json(folder/'mujoco-prefix-watch.json',{})
    if live(old.get('pid'),'tt_isaac.mujoco_box_task_watch',identifier):raise ValueError('Existing CPU observer still live')
    report=dict(state='watching',pid=os.getpid(),id=identifier,steps=[],source_sha256=digest(__file__),started_at=now(),
        readonly_cpu_observer=True,physics_cpu_fallback=False,task_success=False,reuses_immutable_audits=True)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        while True:
            state=read_json(folder/'status.json',{});count=int(state.get('controls',0));record=latest(folder,count)
            if record:
                # Promote the best immutable record; the mutable alias is never
                # the source of progress and cannot trigger a duplicate child.
                current=read_json(folder/'mujoco-prefix-audit.json',{})
                if current!=record:write_json(folder/'mujoco-prefix-audit.json',record)
                report['controls']=record['controls'];report['latest_passed']=record.get('passed');save()
                if record.get('passed') is False:
                    report.update(state='prefix-failed',reason='Verified committed prefix failed; native task remains untouched');break
            native=live(state.get('pid'),'tt_isaac.mujoco_box_task_rollout',identifier)
            supervisor=read_json(folder/'mujoco-followthrough.json',read_json(folder/'launch.json',{}))
            pending=live(supervisor.get('pid'),'tt_isaac.mujoco_box_task_run',identifier)
            target=(count//50)*50 if native else count
            if target>(record or {}).get('controls',0):
                prefix=folder/'prefix-audits'/f'controls-{target:05d}'
                if prefix.exists():
                    # A failed/incomplete older attempt remains intact. A new
                    # longer committed prefix still checks every earlier step.
                    if count>target and not (folder/'prefix-audits'/f'controls-{count:05d}').exists():target=count
                    else:
                        if not native and not pending:raise ValueError('Terminal prefix exists without closed complete audit')
                        time.sleep(2);continue
                command=[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.mujoco_box_task_prefix','--id',identifier,'--controls',str(target)]
                with (folder/f'prefix-v2-{target:05d}-watch.log').open('x') as stream:
                    child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'JAX_PLATFORMS':'cpu','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
                        stdout=stream,stderr=stream,start_new_session=True)
                item=dict(controls=target,pid=child.pid,state='running');report['steps'].append(item);save()
                while child.poll() is None:time.sleep(1)
                item.update(exit_code=child.returncode,state='finished' if child.returncode==0 else 'observer-error');save()
                if child.returncode:raise ValueError('Read-only prefix auditor exited: '+str(child.returncode))
                continue
            if not native and not pending:
                report.update(state='observed-terminal',controls=count);break
            time.sleep(2)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--id',required=True);run(p.parse_args().id)
