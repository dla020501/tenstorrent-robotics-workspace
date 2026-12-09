"""Audit each new committed prefix of one confirmed actual TGS worker."""
import argparse
import os
from pathlib import Path
import subprocess
import time

from .storage import DATA,ROOT,read_json,write_json,now


def worker_live(pid,identifier):
    path=Path(f'/proc/{pid}')
    try:
        command=(path/'cmdline').read_bytes()
        return (b'tt_isaac.decplm_tgs_task' in command and identifier.encode() in command
            and (path/'stat').read_text().split()[2]!='Z')
    except FileNotFoundError:return False


def run(identifier,pid):
    if not worker_live(pid,identifier):raise ValueError('Require the actual matching live TGS worker')
    directory=DATA/'decplm/rollouts'/identifier;path=directory/'prefix-audit-followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous live prefix watcher')
    report=dict(state='watching',pid=os.getpid(),worker_pid=pid,source_run=identifier,last_checked_control=0,
        started_at=now(),complete_episode_verified=False,physics_cpu_fallback=False)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        while True:
            live=worker_live(pid,identifier);status=read_json(directory/'status.json',{})
            controls=int(status.get('controls',0))
            if controls>report['last_checked_control']:
                command=[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.decplm_tgs_live_audit','--run',identifier]
                log=directory/'live-trajectory-audit.log'
                with log.open('a') as stream:
                    child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'JAX_PLATFORMS':'cpu',
                        'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdout=stream,stderr=stream)
                    report.update(state='auditing',audit_pid=child.pid,requested_control=controls);save()
                    result=child.wait()
                if result:raise RuntimeError('Actual TGS prefix audit failed; inspect '+str(log))
                audit=read_json(directory/'live-trajectory-audit.json',{})
                if not audit.get('passed'):raise ValueError('Actual native prefix did not pass independent C geometry')
                report.update(state='watching',last_checked_control=audit['controls'],audit_passed=True);save()
            if not live or status.get('state') not in {'starting','initializing','running','cancelling'}:
                report.update(state='recorded',worker_state=status.get('state'),worker_live=live);break
            time.sleep(2)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--worker-pid',type=int,required=True)
    args=parser.parse_args();run(args.run,args.worker_pid)
