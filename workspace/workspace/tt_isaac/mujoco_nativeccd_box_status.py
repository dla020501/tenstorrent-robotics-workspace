"""Current original-C box/mesh collision and full-scene evidence."""
import math
from pathlib import Path
from .storage import read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live
from .mujoco_nativeccd_status import geometry_status,connected_status


def status(data):
    folder=Path(data)/'source_nominal/decplm/mujoco-adaptive/nativeccd-box-v1'
    r=read_json(folder/'reference.json',{});c=read_json(folder/'device-contract.json',{});n=read_json(folder/'native.json',{})
    def artifact(name,sha):
        p=folder/name
        return bool(sha and p.is_file() and digest(p)==sha)
    ids=lambda rows: {v.get('case') for v in rows}==set(range(3020)) and len(rows)==3020
    cpu=bool(r.get('passed') and r.get('tables')==132 and r.get('warning_cases')==0 and ids(r.get('cases',[]))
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
    geometry=geometry_status(folder.parent,'nativeccd-box-scene-v1',44,2904,'tt_isaac.mujoco_nativeccd_box_scene');connected=connected_status(folder.parent,geometry['verified'] and native,'nativeccd-box-connected-v1',14,'tt_isaac.mujoco_nativeccd_box_connected')
    from .mujoco_nativeccd_ground_status import status as ground_status
    ground=ground_status(data)
    return dict(cpu_verified=cpu,cpu_cases=len(r.get('cases',[])),explicit_workspace_verified=compiled,native_verified=native,
        native_cases=len(n.get('cases',[])),state=n.get('state','prepared' if compiled else 'pending'),error=n.get('error'),
        maximum_error=n.get('maximum_error') if native else None,cores=n.get('cores'),workspace_device_bytes=n.get('workspace_device_bytes'),
        stack_emitted_frame_sum_bytes=c.get('cross_compile',{}).get('all_emitted_frame_sum_bytes'),
        live=live(n,'tt_isaac.mujoco_nativeccd_box_device'),pid=n.get('pid'),
        geometry=geometry,connected=connected,ground_storage=ground,full_physics_integration_verified=connected['verified'],task_success=False,physics_cpu_fallback=False,
        scope='Device scalar RISC software FP64 convex detector; scene parity and original task success have separate gates; CPU speed comparison pending')
