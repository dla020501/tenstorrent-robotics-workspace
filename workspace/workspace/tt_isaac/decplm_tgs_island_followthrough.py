"""Execute guarded coupled full-scene TGS validation on the reserved chip0."""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now


def run():
    from .decplm_tgs_island_native import checked
    checked();directory=DATA/'decplm/tgs-island';path=directory/'followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous coupled TGS execution evidence')
    report=dict(state='starting',pid=os.getpid(),steps=[],started_at=now(),
        task_success=False,tgs_task_runtime_verified=False,complete_physx_tgs_verified=False,full_goal_achieved=False)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        for name,python,mode in [('export',ROOT/'.venv-mjx/bin/python','export'),('native',Path(sys.executable),'run')]:
            log=DATA.parent/'decplm'/f'tgs-island-{name}.log';command=[str(python),'-m','tt_isaac.decplm_tgs_island_native',mode]
            with log.open('w') as stream:
                process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                    'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            item=dict(name=name,pid=process.pid,state='running',command=command,log=str(log))
            report['steps'].append(item);report['state']=name;save()
            while process.poll() is None:time.sleep(2)
            item.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
            if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
        result=read_json(directory/'native.json',{})
        if not (result.get('passed') and result.get('native_coupled_original_scene_systems_verified')):
            raise ValueError('Actual coupled TGS original-scene validation did not pass')
        report.update(state='checked',native_coupled_tgs_systems_verified=True,
            remaining='Continuous native geometry/physics runtime, source parameter binding and actual original task training/evaluation')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
