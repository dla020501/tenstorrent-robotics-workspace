"""Read-only plots of native task evidence and a separately labelled reference."""
import ast
import math
from pathlib import Path
import re

from .storage import read_json
from .decplm_task_metrics import SUCCESS_CONTRACT


def native_rows(root, identifier, seen=None, through=None):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid task identifier')
    seen=set() if seen is None else seen
    if identifier in seen:raise ValueError('Cyclic checkpoint ancestry')
    seen.add(identifier)
    directory=Path(root)/'rollouts'/identifier
    status=read_json(directory/'status.json',{})
    limit=min(status.get('controls',0),through) if through is not None else status.get('controls',0)
    rows=[];omitted=0
    if status.get('resumed_from'):
        rows,omitted=native_rows(root,status['resumed_from'],seen,status.get('resumed_at_control',0))
        rows=[r for r in rows if r['control']<=limit]
    if status.get('success_contract')!=SUCCESS_CONTRACT:
        return rows,omitted+limit
    log=directory/'worker.log'
    if not log.is_file():return rows,omitted
    with log.open() as stream:
        for line in stream:
            if not line.startswith('CONTROL ') or not line.endswith('\n'):continue
            row=ast.literal_eval(line[len('CONTROL '):])
            if row['control']>limit:continue
            if 'box_origin_height' not in row:
                omitted+=1;continue
            height=float(row['box_bottom_height'])
            if not math.isfinite(height):raise ValueError('Non-finite recorded task height')
            rows.append({'control':row['control'],'seconds':float(row['simulation_seconds']),
                         'lowest_corner_m':height,'hold_seconds':float(row['lift_hold_seconds'])})
    return rows,omitted


def comparison(root, identifier):
    root=Path(root)
    rows,omitted=native_rows(root,identifier)
    status=read_json(root/'rollouts'/identifier/'status.json',{})
    result={'native':{'id':identifier,'state':status.get('state'),'rows':rows,
                      'legacy_height_rows_omitted':omitted,'task_success':bool(status.get('task_success'))},
            'reference':None,'native_success_inferred_from_reference':False,
            'scope':'Same simulation-time axis and lowest collision-box corner; independent CPU reference grants no native task success'}
    ref=root/'reference/physx-nominal-compare-01'
    reference=read_json(ref/'status.json',{})
    if reference.get('state')=='finished' and reference.get('source_unchanged') and (ref/'measurements.json').is_file():
        measurements=read_json(ref/'measurements.json')
        result['reference']={'id':reference['id'],'physics_backend':reference['physics_backend'],
                             'reference_task_success':reference['reference_task_success'],
                             'original_isaaclab_equivalence':reference['original_isaaclab_equivalence'],
                             'rows':[{'control':r['control'],'seconds':r['simulation_seconds'],
                                      'lowest_corner_m':r['box_bottom_height'],'hold_seconds':r['lift_hold_seconds']}
                                     for r in measurements]}
    return result
