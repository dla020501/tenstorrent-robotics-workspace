"""Evidence gate for actual batched collision to mixed Newton connection."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-collision-solver-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native.json',{});auditor=ROOT/'tt_isaac/mujoco_batch_collision_solver_audit.py'
    names=[f'normal-{s}' for s in range(0,18,4)]+['forced-one','forced-all']
    verified=bool(a.get('passed') and a.get('state')=='checked' and a.get('independent_original_c_contacts_verified') and a.get('independent_full_solver_verified') and a.get('original_c_budget_preserved') and a.get('environments')==28 and a.get('distinct_original_states')==18 and a.get('contact_slots')==12495 and a.get('constraint_rows')==37521 and a.get('full_solves')==5 and a.get('unaffected_lane_checks')==3 and [r.get('name') for r in a.get('scenarios',[])]==names and all(r.get('passed') for r in a['scenarios']) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('sources_sha256',{}).get(str(folder/'native.json'))==digest(folder/'native.json') and closed(a.get('sources_sha256')))
    return dict(collision_solver_verified=verified,state='checked' if verified else n.get('state','pending'),environments=28 if verified else 0,distinct_states=18 if verified else 0,contact_slots=12495 if verified else 0,constraint_rows=37521 if verified else 0,full_solves=5 if verified else 0,unaffected_lane_checks=3 if verified else 0,live=live(n,'tt_isaac.mujoco_batch_collision_solver_native'),error=a.get('error') or n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Private pose -> FK -> actual collision -> constraints -> mixed Newton/full force; articulated dynamics remain fixture inputs, no continuous batch physics or throughput claim')
