"""Observe the specific queued detector, then run/audit its CAD geometry bridge."""
import argparse
import os
from pathlib import Path
import subprocess
import time
from .storage import ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_nativeccd_noc_reference import directory as detector_directory
from .mujoco_nativeccd_noc_scene import directory,checked,require_detector


def worker_live(pid):
    try:
        proc=Path('/proc')/str(int(pid));args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        return (proc/'stat').read_text().split()[2]!='Z' and (proc/'cwd').resolve()==ROOT \
            and any(args[i:i+2]==['-m','tt_isaac.mujoco_nativeccd_noc_device'] for i in range(len(args)-1)) and 'native' in args
    except (FileNotFoundError,ProcessLookupError,ValueError,TypeError):return False


def run(pid):
    checked();folder=directory();path=folder/'followthrough.json'
    if path.exists():raise FileExistsError('Preserve CAD bridge followthrough')
    prior=read_json(detector_directory()/'native.json',{})
    if prior.get('pid')!=pid or not worker_live(pid):raise ValueError('Require the specific confirmed-live queued detector')
    report=dict(state='waiting-for-detector',pid=os.getpid(),detector_pid=pid,steps=[],
        source_sha256=digest(__file__),contract_sha256=digest(folder/'contract.json'),passed=False,task_success=False,started_at=now())
    write_json(path,report)
    try:
        # A transient observation delay never restarts or kills the device job.
        while worker_live(pid):
            time.sleep(2)
        checked();require_detector()
        env=os.environ.copy();env['JAX_PLATFORMS']='cpu';env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1'
        for mode,python in [('native',ROOT/'.venv/bin/python'),('audit',ROOT/'.venv-mjx/bin/python')]:
            checked();require_detector()
            with (folder/f'followthrough-{mode}.log').open('xb') as log:
                child=subprocess.Popen([str(python),'-m','tt_isaac.mujoco_nativeccd_noc_scene',mode],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                step=dict(mode=mode,pid=child.pid,state='running');report['steps'].append(step);report['state']=mode;write_json(path,report)
                code=child.wait();step.update(state='finished' if code==0 else 'failed',exit_code=code);write_json(path,report)
                if code:raise RuntimeError('CAD scene '+mode+' failed; inspect preserved log/output')
        audit=read_json(folder/'audit.json',{})
        if not audit.get('passed') or not audit.get('native_geometry_verified') or audit.get('pair_cases')!=1298:raise ValueError('Complete geometry audit missing')
        report.update(state='checked',passed=True,audit_sha256=digest(folder/'audit.json'),geometry_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--detector-pid',type=int,required=True);args=p.parse_args();run(args.detector_pid)
