"""Read isolated CPU evidence without granting device or full-task credit."""
from pathlib import Path
from .storage import read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def local_outputs(folder,hashes,required):
    return bool(set(hashes)==set(required) and all(Path(name).name==name for name in hashes)
        and closed({str(folder/name):sha for name,sha in hashes.items()}))


def cpu_task(data):
    folder=Path(data)/'source_nominal/decplm/mujoco-adaptive/cpu-task-reference-v1'
    r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{})
    current=bool(r.get('passed') and r.get('state')=='finished' and r.get('controls')==750 and r.get('physics_steps')==3000
        and closed(r.get('sources_sha256')) and local_outputs(folder,
            {n:r.get(k) for n,k in [('trajectory.npz','output_sha256'),('trajectory.json','trajectory_sha256'),('initial.npz','initial_sha256')]},
            {'trajectory.npz','trajectory.json','initial.npz'}))
    verified=bool(current and a.get('passed') and a.get('reference_sha256')==digest(folder/'reference.json')
        and a.get('auditor_sha256')==digest(Path(__file__).with_name('mujoco_cpu_task_audit.py'))
        and a.get('controls')==750 and a.get('physics_steps')==3000 and a.get('geometry_predicates_recomputed')
        and a.get('initial_interface_controls')==20 and closed(a.get('native_comparison_sources_sha256'))
        and a.get('reference_task_predicates')==r.get('reference_task_predicates'))
    return dict(verified=verified,source_current=current,state=r.get('state','pending'),controls=r.get('controls',0),
        physics_steps=r.get('physics_steps',0),reference_task_predicates=a.get('reference_task_predicates') if verified else None,
        initial_interface_controls=a.get('initial_interface_controls',0) if verified else 0,
        initial_interface_maximum_errors=a.get('initial_interface_maximum_errors') if verified else None,
        maximum_lift_hold_seconds=a.get('maximum_lift_hold_seconds') if verified else None,
        npu_task_success=False,task_success=False,physics_cpu_fallback=False,
        scope='Independent CPU behavior reference; not a live NPU fallback, physics timing or NPU task success')


def cad_transport(data):
    folder=Path(data)/'source_nominal/decplm/mujoco-adaptive/nativeccd-noc-v1'
    r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{});cases=r.get('cases',[]);tables=r.get('tables',[])
    current=bool(r.get('passed') and r.get('state')=='checked' and r.get('all_raw_vertices_preserved')
        and r.get('cache_bytes')==4096 and len(cases)==1633 and len(tables)==59 and r.get('warning_cases')==0
        and {c.get('case') for c in cases}==set(range(1633))
        and all(c.get('passed') and c.get('contacts')==[c.get('expected_contacts')]*3
            and c.get('expected_contacts') in (0,1) and c.get('warnings')==[0,0,0] for c in cases)
        and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256')) and closed(r.get('oracle_sources_sha256'))
        and local_outputs(folder,r.get('outputs_sha256',{}),{'geometry.npz','all-cases.npz','portable.so','direct.so','cached.so','oracle.so','oracle.c'}))
    verified=bool(current and a.get('passed') and a.get('reference_sha256')==digest(folder/'reference.json')
        and a.get('auditor_sha256')==digest(Path(__file__).with_name('mujoco_nativeccd_noc_audit.py'))
        and a.get('cases')==1633 and a.get('pairs')==59 and a.get('all_raw_vertices_preserved')
        and a.get('original_indices_and_graphs_exact') and a.get('packet_abi_replayed')
        and a.get('all_model_raw_vertices')==r.get('all_model_raw_vertices') and a.get('cache_bytes')==4096)
    from .mujoco_nativeccd_noc_status import status as device_status,scene_status
    device=device_status(folder,verified)
    return dict(cpu_verified=verified,source_current=current,state=r.get('state','pending'),cases=len(cases),pairs=len(tables),
        all_model_raw_vertices=r.get('all_model_raw_vertices'),padded_vertex_bytes=r.get('padded_vertex_bytes'),cache_bytes=r.get('cache_bytes'),
        maximum_error=a.get('maximum_error') if verified else None,transport_reads=a.get('transport_reads') if verified else None,
        transport_hits=a.get('transport_hits') if verified else None,error=r.get('error'),
        device=device,geometry=scene_status(folder.parent,device['native_verified']),
        native_verified=device['native_verified'],connected_physics_verified=False,speedup_verified=False,task_success=False,
        scope='Raw-address/cache detector proof; whole-scene integration and speed require separate evidence')
