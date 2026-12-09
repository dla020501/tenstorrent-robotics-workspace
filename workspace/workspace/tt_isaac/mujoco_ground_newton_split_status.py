"""Ground Newton component evidence, separate from connected physics and timing."""
from pathlib import Path
from .storage import read_json
from .mujoco_g29_status import closed,live
from .mujoco_newton_split_status import current


def all_cases(record):
    return [c.get('case') for c in record.get('cases',[])]==list(range(8)) and all(c.get('passed') for c in record['cases'])


def status(folder):
    folder=Path(folder)
    r,d,a,e,n,na,b=(read_json(folder/name,{}) for name in ('reference.json','native-direction.json','audit-direction.json','export.json','native.json','audit.json','build.json'))
    cpu=bool(current(r,folder) and all_cases(r))
    direction=bool(cpu and current(d,folder) and current(a,folder) and all_cases(d) and all_cases(a)
        and sum(c.get('solves',0) for c in d['cases'])==32 and a.get('solves')==32
        and {c.get('name') for c in d.get('boundaries',[]) if c.get('passed')}=={'identity','singular','nonfinite'})
    exported=bool(direction and current(e,folder) and set(e.get('graphs_sha256',{}))=={'linear','search'}
        and closed({str(folder/k/'codegen/graph_0/main.py'):v for k,v in e['graphs_sha256'].items()}))
    native=bool(exported and current(n,folder) and current(na,folder) and all_cases(n) and all_cases(na)
        and n.get('trace_allocation_tracking') and n.get('physics_cpu_fallback') is False
        and n.get('linear_input_indices')==[0,1,2,4,5,6,7]
        and all(1<=c.get('iterations',0)<=50 for c in n['cases'])
        and n.get('linear_replays')==n.get('search_replays')==sum(c['iterations'] for c in n['cases']))
    activity=None;record=n or b or d or r
    for value,module,name in ((d,'tt_isaac.mujoco_ground_newton_direction_device','direction'),(b,'tt_isaac.mujoco_ground_newton_split_export','export'),(n,'tt_isaac.mujoco_ground_newton_split_native','native')):
        if live(value,module):activity=name;record=value
    return dict(cpu_verified=cpu,direction_verified=direction,exported=exported,native_verified=native,
        state=record.get('state','pending'),cases=len(n.get('cases',[])),direction_solves=sum(c.get('solves',0) for c in d.get('cases',[])),
        linear_replays=n.get('linear_replays',0),search_replays=n.get('search_replays',0),
        live=activity is not None,pid=record.get('pid') if activity else None,activity=activity,error=record.get('error'),
        connected_physics_verified=False,speedup_verified=False)
