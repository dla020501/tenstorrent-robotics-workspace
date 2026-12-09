"""Verify and execute the original full-scene native TGS row chain on chip0."""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_followthrough import alive
from .decplm_parameter_world import digest


def predecessor():
    from .decplm_patch_followthrough import verified_material_predecessor
    from .decplm_patch_native import checked
    verified_material_predecessor(read_json(DATA/'decplm/materials/followthrough.json',{}))
    directory,_=checked();owner=read_json(directory/'followthrough.json',{})
    result=read_json(directory/'native.json',{});contract=read_json(directory/'native-program/contract.json',{})
    if not (owner.get('state')=='checked' and owner.get('native_patch_operators_verified')
            and result.get('passed') and result.get('native_full_scene_patch_operators_verified')
            and len(result.get('cases',[]))==153 and result.get('native_recurrent_patch_calls')==114
            and contract.get('state')=='exported' and contract.get('reference_sha256')==digest(directory/'tensor-reference.json')
            and result.get('reference_sha256')==contract['reference_sha256']
            and result.get('graph_sha256')==digest(directory/'native-program/codegen/graph_0/main.py')):
        raise ValueError('Require actual complete current native recurrent patch proof')


def run():
    from .decplm_tgs_row_native import checked
    checked();predecessor()
    directory=DATA/'decplm/tgs-rows';path=directory/'followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous TGS row execution evidence')
    report=dict(state='starting',pid=os.getpid(),steps=[],started_at=now(),
        task_success=False,tgs_task_runtime_verified=False,complete_physx_tgs_verified=False,full_goal_achieved=False)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        for name,python,mode in [('export',ROOT/'.venv-mjx/bin/python','export'),('native',Path(sys.executable),'run')]:
            log=DATA.parent/'decplm'/f'tgs-rows-{name}.log';command=[str(python),'-m','tt_isaac.decplm_tgs_row_native',mode]
            with log.open('w') as stream:
                process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'1',
                    'OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            item=dict(name=name,pid=process.pid,state='running',command=command,log=str(log))
            report['steps'].append(item);report['state']=name;save()
            while process.poll() is None:time.sleep(2)
            item.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
            if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
        result=read_json(directory/'native.json',{})
        if not (result.get('passed') and result.get('native_original_scene_tgs_row_chain_verified')):
            raise ValueError('Actual native original-scene row proof did not pass')
        report.update(state='checked',native_tgs_row_chain_verified=True,
            remaining='Sequential/coupled contact and drive solve, TGS motion/time integration, source parameter binding and original randomized task runtime')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
