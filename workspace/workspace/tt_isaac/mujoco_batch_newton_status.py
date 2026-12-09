"""Report batch Newton component evidence without full-physics or throughput credit."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    root=Path(root);direction=root/'batch-newton-direction-v1';solver=root/'batch-newton-v1'
    d=read_json(direction/'audit.json',{});a=read_json(solver/'audit.json',{});n=read_json(solver/'native-v2.json',{});failed=read_json(solver/'native.json',{})
    def current(record,name):
        path=ROOT/'tt_isaac'/name
        return bool(record.get('passed') and closed(record.get('sources_sha256')) and record.get('sources_sha256',{}).get(str(path))==digest(path))
    direction_ok=bool(current(d,'mujoco_batch_newton_direction_audit.py') and d.get('batch_sizes')==[4,16] and d.get('original_systems')==160 and d.get('physical_solves')==320 and d.get('failure_isolation_verified') and d.get('recovery_verified') and len(d.get('batches',[]))==50 and len(d.get('boundaries',[]))==6 and all(b.get('passed') for b in [*d['batches'],*d['boundaries']]))
    expected=[(s,[(s+i)%33 for i in range(4)]) for s in range(0,33,4)]
    verified=bool(direction_ok and current(a,'mujoco_batch_newton_audit.py') and a.get('environments')==36 and a.get('distinct_cases')==33 and a.get('original_c_budget_preserved') and a.get('converged_lane_freeze_checks',0)>0 and a.get('linear_replays',0)==a.get('search_replays',-1)>0 and [(b.get('start'),b.get('cases')) for b in a.get('batches',[])]==expected and all(b.get('passed') for b in a['batches']))
    return dict(direction_verified=direction_ok,direction_batch_sizes=[4,16] if direction_ok else [],physical_direction_solves=320 if direction_ok else 0,newton_verified=verified,newton_batch_size=4,newton_environments=36 if verified else 0,freeze_checks=a.get('converged_lane_freeze_checks',0) if verified else 0,state='checked' if verified else n.get('state','pending'),live=live(n,'tt_isaac.mujoco_batch_newton_native_v2'),error=n.get('error'),previous_error=failed.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Original-equation Newton over fixture constraint inputs; live batch contact-to-solver integration, force restoration, fallback, integration and continuous physics remain separate')
