"""Read-only proof closure for native scene geometry and expanded contact rows."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest


def closed(files):
    return bool(files) and all(Path(p).is_file() and digest(p)==sha for p,sha in files.items())


def status(data):
    root=Path(data)/'source_nominal/decplm/mujoco-adaptive';folder=root/'cbox-scene-v1'
    c=read_json(folder/'contract.json')
    if c is None:return None
    native=read_json(folder/'native.json',{});audit=read_json(folder/'audit.json',{})
    ids={r.get('case') for r in c.get('cases',[])}
    current=bool(c.get('passed') and c.get('capacity')==50 and c.get('contact_slots')==12495
        and c.get('constraint_rows')==37521 and c.get('limit_rows')==36 and len(c.get('cases',[]))==22 and len(ids)==22
        and c.get('all_original_pairs_preserved') and c.get('all_original_joint_rows_preserved')
        and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and closed({str(folder/name):sha for name,sha in c.get('files_sha256',{}).items() if Path(name).name==name})
        and all(Path(name).name==name for name in c.get('files_sha256',{})))
    recorded=bool(current and native.get('native_outputs_recorded') and native.get('contract_sha256')==digest(folder/'contract.json')
        and native.get('physics_cpu_fallback') is False and len(native.get('cases',[]))==len(ids)
        and {r.get('case') for r in native['cases']}==ids)
    if recorded:
        recorded=all(Path(r['output_file']).name==r['output_file'] and (folder/r['output_file']).is_file()
            and digest(folder/r['output_file'])==r.get('output_sha256') and r.get('direct_device_geometry') for r in native['cases'])
    verified=bool(recorded and audit.get('passed') and audit.get('device_geometry_to_contacts_verified')
        and audit.get('contract_sha256')==digest(folder/'contract.json') and audit.get('native_sha256')==digest(folder/'native.json')
        and len(audit.get('cases',[]))==len(ids) and {r.get('case') for r in audit['cases']}==ids
        and all(r.get('passed') and r.get('unused_slots_exact') and r.get('pairs')==103
            and all(v==0 for v in r.get('errors',{}).values()) for r in audit['cases']))
    live=False
    try:
        p=Path('/proc')/str(int(native.get('pid')));args=(p/'cmdline').read_bytes().split(b'\0')
        live=(p/'stat').read_text().split()[2]!='Z' and b'tt_isaac.mujoco_cbox_scene' in args and b'native' in args
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    device_summary={k:v for k,v in native.items() if k!='cases'}
    for name in ('build.json','native.json'):
        build=read_json(root/'cbox-solver-device-v1'/name,{})
        try:
            p=Path('/proc')/str(int(build.get('pid')));args=(p/'cmdline').read_bytes().split(b'\0')
            if (p/'stat').read_text().split()[2]!='Z' and b'tt_isaac.mujoco_cbox_solver_device' in args \
                    and (b'export' in args or b'native' in args):
                live=True;device_summary={k:v for k,v in build.items() if k!='cases'}
        except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    solver_dir=root/'cbox-solver-v1';solver=read_json(solver_dir/'reference.json',{})
    solver_current=bool(verified and solver.get('passed') and solver.get('all_rows_force_expansion_exact')
        and solver.get('contact_slots')==7956 and solver.get('constraint_rows')==23904 and len(solver.get('cases',[]))==3
        and all(r.get('passed') and r.get('omitted_jacobian_and_target_exactly_zero') for r in solver['cases'])
        and closed(solver.get('sources_sha256')) and closed(solver.get('recorded_sources_sha256'))
        and closed({str(solver_dir/n):sha for n,sha in solver.get('fixtures_sha256',{}).items() if Path(n).name==n}))
    device_dir=root/'cbox-solver-device-v1';export=read_json(device_dir/'export.json',{});solver_native=read_json(device_dir/'native.json',{})
    solver_device_verified=bool(solver_current and export.get('passed') and closed(export.get('sources_sha256'))
        and export.get('reference_sha256')==digest(solver_dir/'reference.json') and solver_native.get('passed')
        and solver_native.get('sources_sha256')==export.get('sources_sha256') and solver_native.get('graphs_sha256')==export.get('graphs_sha256')
        and solver_native.get('export_sha256')==digest(device_dir/'export.json') and solver_native.get('all_rows_force_expansion_exact')
        and len(solver_native.get('cases',[]))==3 and {r.get('case') for r in solver_native['cases']}=={0,1,2}
        and all(r.get('passed') for r in solver_native['cases'])
        and closed({str(device_dir/n/'codegen/graph_0/main.py'):sha for n,sha in export.get('graphs_sha256',{}).items()})
        and closed({str(device_dir/n):sha for n,sha in solver_native.get('outputs_sha256',{}).items() if Path(n).name==n}))
    plane_dir=root/'cplane-v1';pr=read_json(plane_dir/'reference.json',{});pn=read_json(plane_dir/'native.json',{})
    plane_cpu_verified=bool(pr.get('passed') and pr.get('pairs')==15 and len(pr.get('cases',[]))==36
        and closed(pr.get('sources_sha256')) and closed(pr.get('recorded_sources_sha256'))
        and (plane_dir/'plane.so').is_file() and digest(plane_dir/'plane.so')==pr.get('library_sha256')
        and all(r.get('passed') and Path(r.get('file','')).name==r.get('file') and (plane_dir/r['file']).is_file()
            and digest(plane_dir/r['file'])==r.get('sha256') for r in pr['cases']))
    plane_native_verified=bool(plane_cpu_verified and pn.get('passed') and pn.get('sources_sha256')==pr['sources_sha256']
        and pn.get('reference_sha256')==digest(plane_dir/'reference.json') and len(pn.get('cases',[]))==36
        and {r.get('case') for r in pn['cases']}==set(range(36))
        and all(r.get('passed') and r.get('maximum_error')==0 and Path(r.get('output_file','')).name==r.get('output_file')
            and (plane_dir/r['output_file']).is_file() and digest(plane_dir/r['output_file'])==r.get('output_sha256') for r in pn['cases']))
    previous_connected=read_json(root/'cbox-connected-v1/native.json',{})
    plane_connected=(root/'cbox-cplane-connected-v1/contract.json').is_file()
    connected_dir=root/('cbox-cplane-connected-v1' if plane_connected else 'cbox-connected-v1')
    cc=read_json(connected_dir/'contract.json',{});cn=read_json(connected_dir/'native.json',{})
    connected_current=bool(solver_device_verified and (plane_native_verified or not plane_connected)
        and cc.get('passed') and closed(cc.get('sources_sha256'))
        and closed(cc.get('recorded_sources_sha256'))
        and closed({str(connected_dir/n):sha for n,sha in cc.get('files_sha256',{}).items() if Path(n).name==n})
        and cn.get('contract_sha256')==digest(connected_dir/'contract.json'))
    connected_verified=bool(connected_current and cn.get('passed') and cn.get('connected_physics_verified')
        and len(cn.get('cases',[]))==5 and {r.get('case') for r in cn['cases']}==set(range(5))
        and len(cn.get('own_state',[]))==64 and {r.get('index') for r in cn['own_state']}==set(range(64)))
    prefix_rows=cn.get('cases',[])+cn.get('own_state',[])
    prefix_verified=bool(connected_current and prefix_rows and len(cn.get('cases',[]))<=5 and len(cn.get('own_state',[]))<=64
        and {r.get('case') for r in cn.get('cases',[])}==set(range(len(cn.get('cases',[]))))
        and {r.get('index') for r in cn.get('own_state',[])}==set(range(len(cn.get('own_state',[])))))
    if prefix_verified:
        for row in prefix_rows:
            name=row.get('output_file','');file=connected_dir/name
            prefix_verified=bool(prefix_verified and row.get('passed') and row.get('all_original_broadphase_flags_exact')
                and row.get('expanded_force_observation_shape_exact') and row.get('errors',{}).get('qpos',1)>=0
                and row.get('errors',{}).get('qpos',1)<cc['qpos_absolute_bound']
                and row.get('errors',{}).get('qvel',1)<cc['qvel_absolute_bound']
                and Path(name).name==name and file.is_file() and digest(file)==row.get('output_sha256'))
    connected_verified=bool(connected_verified and prefix_verified)
    try:
        p=Path('/proc')/str(int(cn.get('pid')));args=(p/'cmdline').read_bytes().split(b'\0')
        if (p/'stat').read_text().split()[2]!='Z' and any(m in args for m in
                (b'tt_isaac.mujoco_cbox_connected',b'tt_isaac.mujoco_cplane_connected')) and b'native' in args:
            live=True;device_summary={k:v for k,v in cn.items() if k not in ('cases','own_state')}
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    try:
        p=Path('/proc')/str(int(pn.get('pid')));args=(p/'cmdline').read_bytes().split(b'\0')
        if (p/'stat').read_text().split()[2]!='Z' and b'tt_isaac.mujoco_cplane' in args and b'native' in args:
            live=True;device_summary={k:v for k,v in pn.items() if k!='cases'}
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    return dict(source_current=current,native_outputs_recorded=recorded,device_geometry_to_contacts_verified=verified,
        cases=len(ids),pairs=103,pair_cases_checked=103*len(ids),native_kinematics_cases=sum(r.get('kind')=='native-kinematics' for r in c['cases']),
        maximum_contacts=max((r.get('maximum_contacts',0) for r in native.get('cases',[])),default=0),
        capacity=50,contact_slots=12495,constraint_rows=37521,compact_contact_slots=7956,compact_constraint_rows=23904,
        solver_cpu_verified=solver_current,solver_cases=solver.get('cases',[]),solver_error=solver.get('error'),
        solver_native_verified=solver_device_verified,solver_native_cases=solver_native.get('cases',[]),
        plane_cpu_verified=plane_cpu_verified,plane_native_verified=plane_native_verified,plane_pair_cases=540,
        box_only_connected_state=previous_connected.get('state'),box_only_connected_error=previous_connected.get('error'),
        plane_connected=plane_connected,
        connected_physics_verified=connected_verified,connected_source_current=connected_current,
        connected_prefix_verified=prefix_verified,
        connected_state=cn.get('state'),connected_error=cn.get('error'),connected_cases=len(cn.get('cases',[])),
        connected_own_state_steps=len(cn.get('own_state',[])),
        live=live,device=device_summary,
        full_physics_integration_verified=False,task_success=False,
        scope='Direct native geometry through full50-point box buffers, independently audited; complete dynamics/observations and new original-policy episode still pending')
