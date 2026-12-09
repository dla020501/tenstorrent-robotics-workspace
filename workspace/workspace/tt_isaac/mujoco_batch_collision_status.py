"""Full supported batch collision proof is separate from complete dynamics."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-collision-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native-v2.json',{});b=read_json(folder/'boundaries-v2.json',{})
    schedule=[(size,s,[(s+e)%362 for e in range(size)]) for size in (4,16) for s in range(0,362,size)]
    auditor=ROOT/'tt_isaac/mujoco_batch_collision_audit.py';boundary=ROOT/'tt_isaac/mujoco_batch_collision_boundaries_v2.py'
    collision=bool(a.get('passed') and a.get('independent_original_c_verified') and a.get('all_original_slots_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('environments')==732 and a.get('distinct_original_inputs')==362 and a.get('contact_slots')==12495 and a.get('supported_groups')==46 and a.get('contacts')==6336 and a.get('batch_sizes')==[4,16] and [(r.get('batch_size'),r.get('start'),r.get('cases')) for r in a.get('records',[])]==schedule and all(r.get('passed') and r.get('independent_original_c_verified') for r in a['records']))
    expected=['count-overflow','distance-nan','position-inf','frame-nan','inactive-error','recovery','unsupported-group']
    guards=bool(b.get('passed') and closed(b.get('sources_sha256')) and b.get('sources_sha256',{}).get(str(boundary))==digest(boundary) and b.get('sources_sha256',{}).get(str(folder/'audit.json'))==digest(folder/'audit.json') and b.get('active_error_cases')==4 and b.get('inactive_error_isolated') and b.get('recovery_verified') and b.get('unsupported_group_rejected_before_narrowphase') and [r.get('kind') for r in b.get('cases',[])]==expected and all(r.get('passed') for r in b['cases']) and closed({str(folder/r['file']):r.get('sha256') for r in b['cases'] if 'file' in r}) and b['cases'][-1].get('synthetic_geometry'))
    return dict(collision_verified=collision,boundary_guards_verified=guards,state='checked' if collision and guards else n.get('state','pending'),environments=732 if collision else 0,distinct_inputs=362 if collision else 0,contact_slots=12495 if collision else 0,contacts=6336 if collision else 0,supported_groups=46 if collision else 0,active_groups_seen=len(a.get('active_groups_seen',[])) if collision else 0,boundary_cases=7 if guards else 0,failed_attempts=[dict(file=k,error=read_json(folder/k,{}).get('error')) for k in ('native.json','boundaries.json') if read_json(folder/k,{}).get('state')=='failed'],live=live(n,'tt_isaac.mujoco_batch_collision_native_v2'),error=n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Original geometry -> broadphase -> supported contacts -> all 12495 slots; complete batch dynamics/implicit solve/integration trajectories and throughput remain unverified')
