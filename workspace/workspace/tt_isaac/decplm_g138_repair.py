"""Integrate the newly required original-training contact group and revalidate."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now


def run():
    root=DATA/'decplm';path=root/'training-g138-repair.json';history=root/'history/pre-training-g138'
    if path.exists():raise FileExistsError('Preserve existing g138 repair evidence')
    native=read_json(root/'component-contact-g138-metal.json',{})
    if not native.get('passed') or len(native.get('cases',[]))!=6:
        raise ValueError('Actual training geometry must pass the new native narrowphase first')
    if not (history/'compact/contract.json').is_file() or not (root/'coupled-drive/recorded-contact-layout.json').is_file():
        raise ValueError('Preserve the actual old programs and contact layout before integration')
    identifiers=read_json(root/'compact/contract.json')['groups']
    if 'g138' in identifiers:raise ValueError('Unexpected existing g138 integration; inspect current state')
    identifiers=[*identifiers,'g138'];groups=','.join(identifiers)
    report={'state':'validating','pid':os.getpid(),'task_success':False,'full_goal_achieved':False,
            'steps':[],'groups':identifiers,'started_at':now()}
    def save():write_json(path,{**report,'updated_at':now()})
    def child(name,interpreter,module,*arguments):
        log=DATA.parent/'decplm'/f'g138-{name}.log'
        command=[str(interpreter),'-m',module,*arguments]
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        stage={'name':name,'pid':process.pid,'log':str(log),'state':'running','command':command}
        report['steps'].append(stage);report['current_step']=name;save()
        while process.poll() is None:time.sleep(2)
        stage.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
    os.environ.update(TT_ISAAC_COUPLED_DRIVES='1',TT_ISAAC_JOINT_SPEED_LIMITS='1',
        TT_ISAAC_BROADPHASE_VARIANT='flat2d',TT_ISAAC_DYNAMICS_VARIANT='flat2d',
        TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',TT_ISAAC_AUDIT_BROADPHASE='1',
        TT_ISAAC_TRACE_BROADPHASE='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    cpu=ROOT/'.venv-mjx/bin/python';runtime=Path(sys.executable)
    save()
    try:
        child('compact-reference',cpu,'tt_isaac.decplm_compact','reference','--groups',groups)
        child('compact-export',cpu,'tt_isaac.decplm_compact','export','--groups',groups)
        child('compact-native',runtime,'tt_isaac.decplm_compact','run','--constraint-repeats','3')
        child('coupled-reference',cpu,'tt_isaac.decplm_coupled_drive','reference')
        child('coupled-export',cpu,'tt_isaac.decplm_coupled_drive','export')
        child('coupled-native',runtime,'tt_isaac.decplm_coupled_drive','run')
        child('fixed-assembly',runtime,'tt_isaac.decplm_assembly_probe','--run','runner-coupled-startup-repro-02','--training')
        child('connected-record',runtime,'tt_isaac.decplm_coupled_connected','record','--steps','8')
        child('connected-compare',cpu,'tt_isaac.decplm_coupled_connected','compare')
        child('loaded-trace',runtime,'tt_isaac.decplm_coupled_trace_probe')
        if not (read_json(root/'coupled-drive/connected/validation.json',{}).get('passed')
                and read_json(root/'coupled-drive/world-trace.json',{}).get('passed')):
            raise RuntimeError('Expanded actual-model connected/loaded gates failed')
        report['state']='validated';save()
        # The old failure records and logs remain reviewable before new owners
        # are installed at the same dashboard paths. All old owners are terminal.
        for name in ('coupled-followthrough.json','native-learner-followthrough.json','learned-policy-followthrough.json'):
            old=read_json(root/name,{})
            if old.get('state')!='failed':raise ValueError('Expected a stopped failed predecessor: '+name)
            try:
                if Path(f'/proc/{old["pid"]}/cmdline').read_bytes():raise ValueError('Old predecessor is still live')
            except FileNotFoundError:pass
            shutil.copy2(root/name,history/name);(root/name).unlink()
        log_archive=history/'driver-logs';log_archive.mkdir(exist_ok=True)
        log_root=DATA.parent/'decplm'
        for name in ('coupled-original-training-01.log','coupled-followthrough.log',
                     'native-learner-followthrough.log','learned-policy-followthrough.log'):
            if (log_root/name).exists():shutil.copy2(log_root/name,log_archive/name)
        commands=[('coupled-followthrough','tt_isaac.decplm_coupled_followthrough',
                   ['--run','policy-c20d28a06f59491a','--training-id','runner-coupled-startup-02']),
                  ('native-learner-followthrough','tt_isaac.decplm_native_learner_followthrough',[]),
                  ('learned-policy-followthrough','tt_isaac.decplm_learned_policy_followthrough',[])]
        followers=[]
        for name,module,arguments in commands:
            with (log_root/f'{name}.log').open('w') as stream:
                process=subprocess.Popen([str(runtime),'-m',module,*arguments],cwd=ROOT,env=os.environ.copy(),
                    stdout=stream,stderr=stream,start_new_session=True)
            followers.append({'name':name,'pid':process.pid})
            # Verify the newly created owner before its dependent starts.
            for _ in range(100):
                record=read_json(root/f'{name}.json',{})
                if record.get('pid')==process.pid:break
                if process.poll() is not None:raise RuntimeError('New follower exited during startup: '+name)
                time.sleep(.1)
            else:raise RuntimeError('New follower did not record its actual process: '+name)
        report.update(state='training_restarted',followers=followers,
                      scope='Expanded original contact support validated; prior full750 evaluation retained, fresh original startup training02 launched; whole goal still incomplete')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
