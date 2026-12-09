"""Queue source patch operators after the currently live material controller."""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_followthrough import alive
from .decplm_parameter_world import digest


def verified_material_predecessor(predecessor):
    """A retry resumes only the failed patch stage, after current sealed proof."""
    from . import decplm_material_native as material
    _,directory,reference=material.checked_reference()
    native=read_json(directory/'native.json',{});contract=read_json(directory/'native-programs/contract.json',{})
    if not (predecessor.get('state')=='checked' and predecessor.get('native_material_operators_verified')
            and native.get('state')=='checked' and native.get('passed')
            and native.get('native_material_and_projection_operators_verified')
            and native.get('reference_sha256')==digest(directory/'reference.json')
            and len(native.get('cases',[]))==5 and all(case.get('passed') for case in native['cases'])
            and len(native.get('projection_cases',[]))==1 and native['projection_cases'][0].get('passed')
            and contract.get('state')=='exported' and contract.get('adapter_sha256')==digest(material.__file__)
            and contract.get('reference_sha256')==native['reference_sha256']
            and set(contract.get('programs',{}))=={'combine','project'}):
        raise ValueError('Require current independently checked native material predecessor')
    for name,program in contract['programs'].items():
        graph=directory/f'native-programs/{name}/codegen/graph_0/main.py'
        if digest(graph)!=program['graph_sha256'] or native.get('graphs_sha256',{}).get(name)!=program['graph_sha256']:
            raise ValueError('Predecessor material graph changed')
    identifier=predecessor.get('source_run')
    controller=read_json(DATA/'decplm/interval-wrenches/evaluation-followthrough.json',{})
    rollout=DATA/'decplm/rollouts'/str(identifier);status=read_json(rollout/'status.json',{})
    geometry=read_json(rollout/'trajectory-audit.json',{});events=read_json(rollout/'interval-event-audit.json',{})
    if not (controller.get('state')=='checked' and controller.get('rollout_id')==identifier
            and controller.get('evaluation_execution_verified') and controller.get('interval_event_execution_verified')
            and status.get('state')=='finished' and status.get('controls')==750 and status.get('completed_physics_steps')==3000
            and geometry.get('passed') and geometry.get('controls')==750
            and events.get('passed') and events.get('controls')==750 and events.get('event_execution_verified')):
        raise ValueError('Require actual complete evaluation and independent final audits')


def run():
    from .decplm_patch_native import checked
    checked()
    upstream=DATA/'decplm/materials/followthrough.json';predecessor=read_json(upstream,{})
    owner=predecessor.get('pid')
    if not owner:raise ValueError('Require the recorded material controller')
    predecessor_live=alive(owner,'tt_isaac.decplm_material_followthrough')
    if not predecessor_live:verified_material_predecessor(predecessor)
    path=DATA/'decplm/tgs-contact/followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous patch queue evidence')
    report=dict(state='waiting_for_native_materials',pid=os.getpid(),upstream_pid=owner,started_at=now(),steps=[],
        task_success=False,patch_task_runtime_verified=False,complete_physx_tgs_verified=False,
        full_goal_achieved=False,scope='Native source patch preparation after full interval evaluation/material operators; full TGS integration remains separate')
    def save():write_json(path,{**report,'updated_at':now()})
    def child(name,python,mode):
        log=DATA.parent/'decplm'/f'tgs-patches-{name}.log'
        command=[str(python),'-m','tt_isaac.decplm_patch_native',mode]
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        item=dict(name=name,pid=process.pid,state='running',command=command,log=str(log))
        report['steps'].append(item);report['state']=name;save()
        while process.poll() is None:time.sleep(2)
        item.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
    save()
    try:
        while alive(owner,'tt_isaac.decplm_material_followthrough'):
            predecessor=read_json(upstream,{})
            report['verified_live_predecessor']=dict(pid=owner,state=predecessor.get('state'),observed_at=now())
            save();time.sleep(5)
        predecessor=read_json(upstream,{})
        verified_material_predecessor(predecessor)
        checked()
        child('export',ROOT/'.venv-mjx/bin/python','export')
        child('native',Path(sys.executable),'run')
        result=read_json(DATA/'decplm/tgs-contact/native.json',{})
        if not (result.get('passed') and result.get('native_full_scene_patch_operators_verified')):
            raise RuntimeError('Actual full-scene native patch operators did not pass')
        report.update(state='checked',native_patch_operators_verified=True,
            remaining='Full normal/friction row preparation and coupled TGS/contact/drive runtime with original material-randomized training/evaluation')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
