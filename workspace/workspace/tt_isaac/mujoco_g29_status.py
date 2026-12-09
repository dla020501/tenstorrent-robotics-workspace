"""Read g29 collision/solver/connected proof closure without opening hardware."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest


def closed(files):
    return bool(files) and all(Path(p).is_file() and digest(p)==sha for p,sha in files.items())


def live(record,module):
    try:
        p=Path('/proc')/str(int(record.get('pid')));args=(p/'cmdline').read_bytes().split(b'\0')
        return (p/'stat').read_text().split()[2]!='Z' and module.encode() in args and (b'native' in args or b'export' in args)
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):return False


def status(data):
    root=Path(data)/'source_nominal/decplm/mujoco-adaptive';folder=root/'g29-v1'
    r=read_json(folder/'reference.json')
    if r is None:return None
    e=read_json(folder/'export.json',{});native_folder=root/'g29-rowmajor-v1'
    n=read_json(native_folder/'native.json',{})
    cpu=bool(r.get('passed') and r.get('pairs')==36 and r.get('contact_slots')==144 and len(r.get('cases',[]))==11
        and {v.get('case') for v in r['cases']}==set(range(11)) and closed(r.get('sources_sha256'))
        and closed(r.get('recorded_sources_sha256')) and (folder/'geometry.npz').is_file()
        and digest(folder/'geometry.npz')==r.get('geometry_sha256'))
    if cpu:
        for row in r['cases']:
            cpu=cpu and row.get('passed')
            for name,key in [('input_file','input_sha256'),('output_file','output_sha256')]:
                file=folder/row[name];cpu=cpu and Path(row[name]).name==row[name] and file.is_file() and digest(file)==row.get(key)
    exported=bool(cpu and e.get('passed') and e.get('all_rewritten_cpu_cases_verified')
        and e.get('sources_sha256')==r.get('sources_sha256') and e.get('reference_sha256')==digest(folder/'reference.json')
        and (folder/'codegen/graph_0/main.py').is_file() and digest(folder/'codegen/graph_0/main.py')==e.get('graph_sha256'))
    native=bool(exported and n.get('passed') and n.get('sources_sha256')==r.get('sources_sha256')
        and closed(n.get('runtime_sources_sha256')) and n.get('large_repeat_calls',0)>0
        and n.get('export_sha256')==digest(folder/'export.json') and n.get('graph_sha256')==e.get('graph_sha256')
        and len(n.get('cases',[]))==11 and {v.get('case') for v in n['cases']}==set(range(11)))
    if native:
        for row in n['cases']:
            file=native_folder/row['file'];native=native and row.get('passed') and Path(row['file']).name==row['file'] and file.is_file() and digest(file)==row.get('sha256')
    sr=root/'g29-solver-v1';reference=read_json(sr/'reference.json',{})
    solver_cpu=bool(native and reference.get('passed') and reference.get('contact_slots')==8100 and reference.get('constraint_rows')==24336
        and reference.get('full_contact_slots')==12495 and reference.get('full_constraint_rows')==37521 and reference.get('all_rows_force_expansion_exact')
        and len(reference.get('cases',[]))==4 and all(v.get('passed') for v in reference['cases'])
        and closed(reference.get('sources_sha256')) and closed(reference.get('recorded_sources_sha256'))
        and closed({str(sr/k):v for k,v in reference.get('fixtures_sha256',{}).items() if Path(k).name==k}))
    sd=root/'g29-solver-device-v1';se=read_json(sd/'export.json',{});sn=read_json(sd/'native.json',{})
    solver_native=bool(solver_cpu and se.get('passed') and closed(se.get('sources_sha256'))
        and se.get('reference_sha256')==digest(sr/'reference.json') and sn.get('passed')
        and sn.get('sources_sha256')==se.get('sources_sha256') and sn.get('graphs_sha256')==se.get('graphs_sha256')
        and sn.get('export_sha256')==digest(sd/'export.json') and sn.get('all_rows_force_expansion_exact')
        and len(sn.get('cases',[]))==4 and {v.get('case') for v in sn['cases']}==set(range(4))
        and all(v.get('passed') for v in sn['cases'])
        and closed({str(sd/k/'codegen/graph_0/main.py'):v for k,v in se.get('graphs_sha256',{}).items()})
        and closed({str(sd/k):v for k,v in sn.get('outputs_sha256',{}).items() if Path(k).name==k}))
    cd=root/'g29-connected-v1';cc=read_json(cd/'contract.json',{});cn=read_json(cd/'native.json',{})
    connected_current=bool(solver_native and cc.get('passed') and closed(cc.get('sources_sha256'))
        and closed(cc.get('recorded_sources_sha256')) and closed({str(cd/k):v for k,v in cc.get('files_sha256',{}).items() if Path(k).name==k})
        and cn.get('contract_sha256')==digest(cd/'contract.json'))
    cases=cn.get('cases',[]);own=cn.get('own_state',[]);prefix=bool(connected_current and cases+own
        and len(cases)<=5 and {v.get('case') for v in cases}==set(range(len(cases)))
        and len(own)<=64 and {v.get('index') for v in own}==set(range(len(own))))
    if prefix:
        for row in cases+own:
            name=row.get('output_file','');file=cd/name
            prefix=bool(prefix and row.get('passed') and row.get('all_original_broadphase_flags_exact')
                and row.get('expanded_force_observation_shape_exact') and 0<=row.get('errors',{}).get('qpos',1)<cc['qpos_absolute_bound']
                and 0<=row.get('errors',{}).get('qvel',1)<cc['qvel_absolute_bound'] and Path(name).name==name
                and file.is_file() and digest(file)==row.get('output_sha256'))
    connected=bool(prefix and cn.get('passed') and cn.get('connected_physics_verified') and len(cases)==5 and len(own)==64)
    owner=None
    for sub,module in [('g29-v1','tt_isaac.mujoco_g29'),('g29-rowmajor-v1','tt_isaac.mujoco_g29_runtime'),('g29-solver-device-v1','tt_isaac.mujoco_g29_solver_device'),('g29-connected-v1','tt_isaac.mujoco_g29_connected')]:
        for name in ('build.json','native.json'):
            record=read_json(root/sub/name,{})
            if live(record,module):owner={k:v for k,v in record.items() if k not in ('cases','own_state','runtime')}
    return dict(cpu_verified=bool(cpu),export_verified=bool(exported),native_verified=bool(native),cpu_cases=11,native_cases=len(n.get('cases',[])),
        pairs=36,contact_slots=144,solver_contact_slots=8100,solver_constraint_rows=24336,
        solver_cpu_verified=solver_cpu,solver_native_verified=solver_native,solver_cases=len(sn.get('cases',[])),
        native_error=n.get('error'),solver_error=sn.get('error'),live=bool(owner),device=owner,
        connected_source_current=connected_current,connected_prefix_verified=prefix,connected_state=cn.get('state'),connected_error=cn.get('error'),
        connected_cases=len(cases),connected_own_state_steps=len(own),connected_physics_verified=connected,task_success=False,
        scope='Original36 mesh pairs; static/current geometry collision and expanded solver checks are separate from connected physics/task success')
