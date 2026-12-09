"""Record and independently check continuous original-scene TGS steps on chip0."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA, ROOT, read_json, write_json, now


def run(collision_groups=(),recorded_geometry=None,compact_edge_selection=False):
    from .decplm_tgs_world import checked_native
    checked_native()
    directory = DATA/'decplm/tgs-island/connected'
    path = directory/'followthrough.json'
    if path.exists():
        raise FileExistsError('Preserve previous continuous TGS execution evidence')
    report = dict(state='starting', pid=os.getpid(), steps=[], started_at=now(),
                  task_success=False, full_goal_achieved=False)
    def save():
        write_json(path, {**report, 'updated_at': now()})
    save()
    try:
        jobs=[]
        for group in collision_groups:
            known={g['id'] for g in read_json(DATA/'decplm/runtime/schema.json')['groups']}
            if group not in known or not recorded_geometry:raise ValueError('Require original-model collision group and actual recorded geometry')
            for mode in ('reference','export','run'):
                args=[mode,'--group',group]
                if mode=='reference':args+=['--recorded-geometry',str(recorded_geometry)]
                if compact_edge_selection:args+=['--compact-edge-selection']
                if mode=='run' and compact_edge_selection:args+=['--large-repeat']
                jobs.append((f'{group}-{mode}',Path(sys.executable) if mode=='run' else ROOT/'.venv-mjx/bin/python','tt_isaac.decplm_collision',args))
        jobs += [(name,python,'tt_isaac.decplm_tgs_connected',[name]) for name,python in
            [('record',Path(sys.executable)),('compare',ROOT/'.venv-mjx/bin/python')]]
        for name, python, module, args in jobs:
            log = DATA.parent/'decplm'/f'tgs-connected-{name}.log'
            command = [str(python), '-m', module, *args]
            with log.open('w') as stream:
                process = subprocess.Popen(command, cwd=ROOT, env={**os.environ,
                    'TT_VISIBLE_DEVICES': '0', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
                    stdout=stream, stderr=stream, start_new_session=True)
            item = dict(name=name, pid=process.pid, state='running', command=command, log=str(log))
            report['steps'].append(item)
            report['state'] = name
            save()
            while process.poll() is None:
                time.sleep(2)
            item.update(state='finished' if process.returncode == 0 else 'failed', exit_code=process.returncode)
            save()
            if process.returncode:
                raise RuntimeError(name+' failed; inspect '+str(log))
        result = read_json(directory/'validation.json', {})
        if not (result.get('passed') and result.get('continuous_native_original_scene_physics_verified')):
            raise ValueError('Continuous original-scene TGS independent comparison did not pass')
        report.update(state='checked', continuous_native_original_scene_physics_verified=True,
            remaining='Adaptive original task execution, original Isaac parameter binding and complete SDK fidelity')
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        save()
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--collision-groups',default='')
    parser.add_argument('--recorded-geometry');parser.add_argument('--compact-edge-selection',action='store_true');args=parser.parse_args()
    run(tuple(filter(None,args.collision_groups.split(','))),args.recorded_geometry,args.compact_edge_selection)
