"""Current g29/g30/g31 collision, full solver and connected-scene evidence."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def component(root,group):
    folder=root/(group+'-v1');runtime=root/(group+'-rowmajor-v1')
    r=read_json(folder/'reference.json',{});e=read_json(folder/'export.json',{});n=read_json(runtime/'native.json',{})
    count,slots=(72,72) if group=='g31' else (36,144)
    cpu=bool(r.get('passed') and r.get('pairs')==count and r.get('contact_slots')==slots and len(r.get('cases',[]))==11
        and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256'))
        and (folder/'geometry.npz').is_file() and digest(folder/'geometry.npz')==r.get('geometry_sha256'))
    if cpu:
        for row in r['cases']:
            for name,key in [('input_file','input_sha256'),('output_file','output_sha256')]:
                cpu=bool(cpu and row.get('passed') and Path(row[name]).name==row[name] and (folder/row[name]).is_file()
                    and digest(folder/row[name])==row.get(key))
    exported=bool(cpu and e.get('passed') and e.get('sources_sha256')==r.get('sources_sha256')
        and e.get('reference_sha256')==digest(folder/'reference.json') and (folder/'codegen/graph_0/main.py').is_file()
        and digest(folder/'codegen/graph_0/main.py')==e.get('graph_sha256'))
    native=bool(exported and n.get('passed') and n.get('sources_sha256')==r.get('sources_sha256')
        and closed(n.get('runtime_sources_sha256')) and n.get('export_sha256')==digest(folder/'export.json')
        and n.get('graph_sha256')==e.get('graph_sha256') and len(n.get('cases',[]))==11
        and {v.get('case') for v in n['cases']}==set(range(11)))
    if native:
        for row in n['cases']:
            file=runtime/row['file'];native=bool(native and row.get('passed') and Path(row['file']).name==row['file']
                and file.is_file() and digest(file)==row.get('sha256'))
    return dict(group=group,pairs=count,contact_slots=slots,cpu_verified=cpu,native_verified=native,
        native_cases=len(n.get('cases',[])),error=n.get('error'),task_success=False)


def status(data):
    root=Path(data)/'source_nominal/decplm/mujoco-adaptive'
    if not (root/'g30-v1/reference.json').is_file():return None
    components=[component(root,g) for g in ('g29','g30','g31')];collisions=all(v['native_verified'] for v in components)
    sr=root/'g293031-solver-v1';r=read_json(sr/'reference.json',{})
    cpu=bool(collisions and r.get('passed') and r.get('contact_slots')==8316 and r.get('constraint_rows')==24984
        and r.get('full_contact_slots')==12495 and r.get('full_constraint_rows')==37521 and r.get('all_rows_force_expansion_exact')
        and len(r.get('cases',[]))==6 and all(v.get('passed') for v in r['cases']) and closed(r.get('sources_sha256'))
        and closed(r.get('recorded_sources_sha256'))
        and closed({str(sr/k):v for k,v in r.get('fixtures_sha256',{}).items() if Path(k).name==k}))
    sd=root/'g293031-solver-device-v1';e=read_json(sd/'export.json',{});n=read_json(sd/'native.json',{})
    native=bool(cpu and e.get('passed') and closed(e.get('sources_sha256')) and e.get('reference_sha256')==digest(sr/'reference.json')
        and n.get('passed') and n.get('sources_sha256')==e.get('sources_sha256') and n.get('graphs_sha256')==e.get('graphs_sha256')
        and n.get('export_sha256')==digest(sd/'export.json') and n.get('all_rows_force_expansion_exact')
        and len(n.get('cases',[]))==6 and {v.get('case') for v in n['cases']}==set(range(6)) and all(v.get('passed') for v in n['cases'])
        and closed({str(sd/k/'codegen/graph_0/main.py'):v for k,v in e.get('graphs_sha256',{}).items()})
        and closed({str(sd/k):v for k,v in n.get('outputs_sha256',{}).items() if Path(k).name==k}))
    cd=root/'mesh-connected-v1';c=read_json(cd/'contract.json',{});cn=read_json(cd/'native.json',{})
    current=bool(native and c.get('passed') and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and closed({str(cd/k):v for k,v in c.get('files_sha256',{}).items() if Path(k).name==k})
        and cn.get('contract_sha256')==digest(cd/'contract.json'))
    cases=cn.get('cases',[]);own=cn.get('own_state',[])
    passed_own=[]
    for row in own:
        if not row.get('passed'):break
        passed_own.append(row)
    all_records_passed=all(r.get('passed') for r in cases+own)
    prefix=bool(current and cases+passed_own and len(cases)<=5 and len(own)<=64
        and {v.get('case') for v in cases}==set(range(len(cases))) and {v.get('index') for v in own}==set(range(len(own))))
    if prefix:
        for row in cases+passed_own:
            name=row.get('output_file','');file=cd/name
            prefix=bool(prefix and row.get('passed') and row.get('all_original_broadphase_flags_exact')
                and row.get('expanded_force_observation_shape_exact') and 0<=row.get('errors',{}).get('qpos',1)<c['qpos_absolute_bound']
                and 0<=row.get('errors',{}).get('qvel',1)<c['qvel_absolute_bound'] and Path(name).name==name and file.is_file()
                and digest(file)==row.get('output_sha256'))
    connected=bool(prefix and all_records_passed and cn.get('passed') and cn.get('connected_physics_verified') and len(cases)==5 and len(own)==64)
    host_dir=Path(data)/'nativeccd-port-v1';host=read_json(host_dir/'first-failure-host-reference.json',{})
    host_verified=bool(host.get('passed') and not host.get('native_verified') and len(host.get('cases',[]))==8
        and all(r.get('passed') and r.get('contacts')==1 and r.get('maximum_error')==0 for r in host['cases'])
        and closed(host.get('sources_sha256')) and Path(host.get('source_file','')).is_file()
        and digest(host['source_file'])==host.get('source_sha256'))
    owner=None
    modules=[]
    for group in ('g29','g30','g31'):
        modules += [(group+'-v1','tt_isaac.mujoco_'+group),(group+'-rowmajor-v1','tt_isaac.mujoco_'+group+'_runtime')]
    modules += [('g293031-solver-device-v1','tt_isaac.mujoco_g293031_solver_device'),('mesh-connected-v1','tt_isaac.mujoco_mesh_connected')]
    for sub,module in modules:
        for name in ('build.json','native.json'):
            record=read_json(root/sub/name,{})
            if live(record,module):owner={k:v for k,v in record.items() if k not in ('cases','own_state','runtime')}
    from .mujoco_nativeccd_status import status as ccd_status
    ccd=ccd_status(data)
    if ccd['live']:owner=dict(state=ccd['state'],pid=ccd['pid'],component='native CCD',cores=ccd['cores'])
    for key in ('geometry','connected','ground_storage'):
        if ccd[key]['live']:owner=dict(state=ccd[key]['state'],pid=ccd[key]['pid'],component='native CCD '+key)
    from .mujoco_nativeccd_box_status import status as box_status
    box=box_status(data)
    if box['live']:owner=dict(state=box['state'],pid=box['pid'],component='box/mesh native CCD')
    for key in ('geometry','connected'):
        if box[key]['live']:owner=dict(state=box[key]['state'],pid=box[key]['pid'],component='box/mesh CCD '+key)
    from .mujoco_reference_status import cpu_task,cad_transport
    from .mujoco_cad_status import status as cad_status
    capability=cad_status(data)
    for name,v in [('additional',capability['additional']),('plane/mesh',capability['plane_mesh']['device']),('allrows',capability['allrows'])]:
        if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD '+name)
    for name in ('extended_geometry','legacy_geometry','connected'):
        v=capability[name]
        if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD '+name)
    v=capability['precision_integrator']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD precision integrator')
    v=capability['precision_kinematics']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD precision kinematics')
    v=capability['precision_implicit']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD precision implicit solve')
    v=capability['timing']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD matched timing')
    v=capability['active_rows']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD active rows '+str(v['activity']))
    v=capability['active_connected']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD active rows connected')
    v=capability['active_timing']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD active rows matched timing')
    v=capability['pre_timing']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD preconstraint matched timing')
    v=capability['pre_connected']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD preconstraint connected')
    v=capability['preconstraint']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD preconstraint '+str(v['activity']))
    v=capability['active_profile']
    if v['live']:owner=dict(state=v['state'],pid=v['pid'],component='CAD active rows stage profile')
    cad=cad_transport(data)
    if cad['device']['device_active']:
        v=cad['device'];owner=dict(state=v['state'],pid=v['pid'],component='raw CAD NoC CCD')
    if cad['geometry']['live']:
        v=cad['geometry'];owner=dict(state=v['state'],pid=v.get('pid'),component='raw CAD NoC geometry')
    return dict(components=components,collision_native_verified=collisions,solver_cpu_verified=cpu,solver_native_verified=native,
        solver_contact_slots=8316,solver_constraint_rows=24984,solver_cases=len(n.get('cases',[])),solver_error=n.get('error'),
        connected_source_current=current,connected_prefix_verified=prefix,connected_physics_verified=connected,
        connected_state=cn.get('state'),connected_error=cn.get('error'),connected_cases=len(cases),connected_own_state_steps=len(own),
        connected_passed_own_state_steps=len(passed_own) if prefix else 0,connected_failed_own_state_steps=sum(not r.get('passed') for r in own),
        nativeccd_host_verified=host_verified,nativeccd_host_cases=len(host.get('cases',[])),nativeccd_native_verified=ccd['native_verified'],nativeccd=ccd,nativeccd_box=box,
        cpu_task_reference=cpu_task(data),cad_vertex_transport=cad,
        cad_capability=capability,
        live=bool(owner),device=owner,task_success=False,full_task_verified=False)
