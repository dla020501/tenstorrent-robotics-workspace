"""Read-only native CCD evidence; component parity never grants task credit."""
import math
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def geometry_status(root,profile='nativeccd-scene-v1',case_count=69,pair_cases=3312,module='tt_isaac.mujoco_nativeccd_scene'):
    folder=root/profile;c=read_json(folder/'contract.json',{});n=read_json(folder/'native.json',{});a=read_json(folder/'audit.json',{})
    current=bool(c.get('passed') and len(c.get('cases',[]))==case_count and c.get('pair_cases')==pair_cases
        and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and closed({str(folder/k):v for k,v in c.get('files_sha256',{}).items() if Path(k).name==k}))
    verified=bool(current and n.get('native_outputs_recorded') and a.get('passed') and a.get('native_geometry_verified')
        and a.get('pair_cases')==pair_cases and len(a.get('cases',[]))==case_count and {v.get('case') for v in a['cases']}==set(range(case_count))
        and (folder/'native.json').is_file() and a.get('native_sha256')==digest(folder/'native.json')
        and n.get('contract_sha256')==digest(folder/'contract.json') and a.get('contract_sha256')==digest(folder/'contract.json')
        and (folder/'oracle.c').is_file() and digest(folder/'oracle.c')==a.get('oracle_source_sha256')
        and (folder/'oracle.so').is_file() and digest(folder/'oracle.so')==a.get('oracle_sha256'))
    if verified:
        for row in a['cases']:
            name=row.get('output_file','');p=folder/name
            verified=bool(verified and row.get('passed') and row.get('direct_device_geometry') and Path(name).name==name
                and p.is_file() and digest(p)==row.get('output_sha256'))
    return dict(verified=verified,source_current=current,cases=len(a.get('cases',[])),pair_cases=a.get('pair_cases',0),
        state=a.get('state',n.get('state','pending')),error=a.get('error',n.get('error')),live=live(n,module),pid=n.get('pid'))


def connected_status(root,geometry_verified,profile='nativeccd-connected-v1',saved_cases=5,module='tt_isaac.mujoco_nativeccd_connected'):
    folder=root/profile;c=read_json(folder/'contract.json',{});n=read_json(folder/'native.json',{})
    current=bool(geometry_verified and c.get('passed') and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and closed({str(folder/k):v for k,v in c.get('files_sha256',{}).items() if Path(k).name==k})
        and n.get('contract_sha256')==digest(folder/'contract.json'))
    cases=n.get('cases',[]);own=n.get('own_state',[]);prefix=[]
    for row in own:
        if not row.get('passed'):break
        prefix.append(row)
    valid=bool(current and len(cases)<=saved_cases and len(own)<=64 and {r.get('case') for r in cases}==set(range(len(cases)))
        and {r.get('index') for r in own}==set(range(len(own))))
    if valid:
        for row in cases+prefix:
            name=row.get('output_file','');p=folder/name
            valid=bool(valid and row.get('passed') and row.get('all_original_broadphase_flags_exact')
                and row.get('expanded_force_observation_shape_exact') and Path(name).name==name and p.is_file() and digest(p)==row.get('output_sha256')
                and 0<=row.get('errors',{}).get('qpos',1)<c['qpos_absolute_bound'] and 0<=row.get('errors',{}).get('qvel',1)<c['qvel_absolute_bound'])
    verified=bool(valid and n.get('passed') and n.get('connected_physics_verified') and len(cases)==saved_cases and len(own)==64
        and all(r.get('passed') for r in cases+own))
    return dict(source_current=current,prefix_verified=bool(valid and (cases or prefix)),verified=verified,state=n.get('state','pending'),
        cases=len(cases),own_state_steps=len(own),passed_own_state_steps=len(prefix) if valid else 0,
        failed_own_state_steps=sum(not r.get('passed') for r in own),error=n.get('error'),
        live=live(n,module),pid=n.get('pid'),task_success=False)


def status(data):
    folder=Path(data)/'source_nominal/decplm/mujoco-adaptive/nativeccd-os-v1'
    r=read_json(folder/'reference.json',{});c=read_json(folder/'device-contract.json',{});n=read_json(folder/'native.json',{})
    def artifact(name,sha):
        p=folder/name
        return bool(sha and p.is_file() and digest(p)==sha)
    ids=lambda rows: {v.get('case') for v in rows}==set(range(4112)) and len(rows)==4112
    cpu=bool(r.get('passed') and r.get('tables')==144 and r.get('warning_cases')==0 and ids(r.get('cases',[]))
        and all(v.get('passed') for v in r['cases']) and closed(r.get('sources_sha256'))
        and closed(r.get('recorded_sources_sha256')) and closed(r.get('oracle_sources_sha256'))
        and artifact('all-cases.npz',r.get('output_sha256')) and artifact('geometry.npz',r.get('geometry_sha256'))
        and artifact('portable.so',r.get('library_sha256')) and artifact('oracle.so',r.get('oracle_sha256')))
    compiled=bool(cpu and c.get('passed') and ids(c.get('cases',[])) and all(v.get('passed') for v in c['cases'])
        and closed(c.get('sources_sha256')) and artifact('reference.json',c.get('reference_sha256'))
        and artifact('all-cases.npz',c.get('expected_sha256')) and artifact('geometry.npz',c.get('geometry_sha256'))
        and artifact('device-cpu-output.npz',c.get('cpu_output_sha256')) and artifact('device.so',c.get('library_sha256'))
        and c.get('cross_compile',{}).get('passed') and artifact('device-bh.elf',c.get('cross_compile',{}).get('elf_sha256'))
        and artifact('device-bh.su',c.get('cross_compile',{}).get('stack_sha256'))
        and 0<c.get('cross_compile',{}).get('all_emitted_frame_sum_bytes',0)<=6144)
    def native_case(v):
        s=v.get('stats',[]);error=v.get('maximum_error')
        return bool(v.get('passed') and v.get('contacts')==v.get('expected_contacts') and v.get('contacts') in (0,1)
            and isinstance(error,(int,float)) and math.isfinite(error) and 0<=error<=5e-10
            and len(s)==8 and all(math.isfinite(x) for x in s) and s[3]==0 and 0<s[6]<=122880)
    native=bool(compiled and n.get('passed') and n.get('native_verified') and n.get('sources_sha256')==c.get('sources_sha256')
        and artifact('device-contract.json',n.get('contract_sha256')) and artifact('native-output.npz',n.get('output_sha256'))
        and ids(n.get('cases',[])) and all(native_case(v) for v in n['cases']))
    geometry=geometry_status(folder.parent);connected=connected_status(folder.parent,geometry['verified'] and native)
    from .mujoco_nativeccd_ground_status import status as ground_status
    ground=ground_status(data)
    return dict(cpu_verified=cpu,cpu_cases=len(r.get('cases',[])),explicit_workspace_verified=compiled,native_verified=native,
        native_cases=len(n.get('cases',[])),state=n.get('state','prepared' if compiled else 'pending'),error=n.get('error'),
        maximum_error=n.get('maximum_error') if native else None,cores=n.get('cores'),workspace_device_bytes=n.get('workspace_device_bytes'),
        stack_emitted_frame_sum_bytes=c.get('cross_compile',{}).get('all_emitted_frame_sum_bytes'),
        live=live(n,'tt_isaac.mujoco_nativeccd_os_device'),pid=n.get('pid'),
        geometry=geometry,connected=connected,ground_storage=ground,full_physics_integration_verified=connected['verified'],task_success=False,physics_cpu_fallback=False,
        scope='Device scalar RISC software FP64 convex detector; scene parity and original task success have separate gates; CPU speed comparison pending')
