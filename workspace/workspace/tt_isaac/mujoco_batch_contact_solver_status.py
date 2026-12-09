"""Live contact/solver component milestone, distinct from a complete batched step."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    root=Path(root);folder=root/'batch-contact-solver-v1';a=read_json(folder/'audit.json',{});m=read_json(root/'batch-material-v1/audit.json',{});n=read_json(folder/'native-v2.json',{})
    def current(record,name):
        p=ROOT/'tt_isaac'/name
        return bool(record.get('passed') and closed(record.get('sources_sha256')) and record.get('sources_sha256',{}).get(str(p))==digest(p))
    names=('normal','overflow','negative-index','too-large-index','duplicate-index','upstream-failure','nonfinite-force','inactive-nan','recovery')
    material=bool(current(m,'mujoco_batch_material_audit.py') and m.get('batch_sizes')==[4,16] and m.get('environments')==180 and m.get('full_force_rows')==37521 and m.get('error_isolation_verified') and m.get('recovery_verified') and [(r.get('batch_size'),r.get('name')) for r in m.get('cases',[])]==[(b,k) for b in (4,16) for k in names] and all(r.get('passed') for r in m['cases']))
    expected=[(s,[(s+i)%33 for i in range(4)]) for s in range(0,33,4)]
    verified=bool(material and current(a,'mujoco_batch_contact_solver_audit.py') and a.get('environments')==36 and a.get('distinct_cases')==33 and a.get('constraint_replays')==9 and a.get('newton_replays',0)>0 and a.get('device_full_force_restoration_verified') and a.get('original_c_budget_preserved') and [(r.get('start'),r.get('cases')) for r in a.get('batches',[])]==expected and all(r.get('passed') for r in a['batches']))
    return dict(material_verified=material,material_environments=180 if material else 0,live_contact_solver_verified=verified,batch_size=4,environments=36 if verified else 0,newton_replays=a.get('newton_replays',0) if verified else 0,full_force_rows=37521,state='checked' if verified else n.get('state','pending'),live=live(n,'tt_isaac.mujoco_batch_contact_solver_native_v2'),error=n.get('error'),previous_error=read_json(folder/'native.json',{}).get('error'),physics_cpu_fallback=False,full_fallback_verified=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Live device selection, gathered constraints, Newton and full force restoration; contact geometry and free dynamics enter as original fixtures, not yet a complete batched step')
