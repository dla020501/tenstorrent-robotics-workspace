"""Trace the first failing overlap's selected edges; no task or full-group credit."""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,write_json,now


def run():
    path=DATA/'decplm/tgs-island/g33-selected-followthrough.json'
    if path.exists():raise FileExistsError('Preserve earlier g33 selection diagnostic')
    report=dict(state='starting',pid=os.getpid(),steps=[],started_at=now(),task_success=False,
        scope='Selected edges of all 30 full-hull g33 pairs; diagnostic, not full collision or original-task validation')
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        for mode in ('reference','export','run'):
            python=Path(sys.executable) if mode=='run' else ROOT/'.venv-mjx/bin/python'
            command=[str(python),'-m','tt_isaac.decplm_convex_probe',mode,'--group','g33','--stage','selected']
            if mode=='run':command+=['--large-repeat']
            log=DATA.parent/'decplm'/f'tgs-g33-selected-{mode}.log'
            with log.open('w') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'1',
                    'OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            step=dict(name=mode,pid=child.pid,command=command,log=str(log),state='running')
            report['steps'].append(step);report['state']=mode;save()
            while child.poll() is None:time.sleep(2)
            step.update(state='finished' if child.returncode==0 else 'failed',exit_code=child.returncode);save()
            if child.returncode:raise RuntimeError(mode+' selected-edge diagnostic failed')
        report['state']='recorded'
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
