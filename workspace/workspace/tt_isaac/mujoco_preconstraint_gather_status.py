"""Expose independent gather/constraint evidence without full-world credit."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(folder):
    folder=Path(folder);g=read_json(folder/'gather-v2-audit.json',{});p=read_json(folder/'pipeline-audit.json',{})
    def valid(a,filename):
        return bool(a.get('passed') and [v.get('case') for v in a.get('cases',[])]==list(range(33)) and all(v.get('passed') for v in a['cases']) and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(ROOT/'tt_isaac'/filename))==digest(ROOT/'tt_isaac'/filename))
    gathered=valid(g,'mujoco_preconstraint_gather_audit.py') and len(g.get('boundaries',[]))==8 and all(v.get('passed') for v in g['boundaries']) and g.get('recovery_verified') is True
    pipeline=bool(gathered and valid(p,'mujoco_preconstraint_gather_pipeline_audit.py') and p.get('trace_replays')==33)
    return dict(gather_verified=bool(gathered),constraint_pipeline_verified=pipeline,cases=33 if pipeline else 0,boundaries=8 if gathered else 0,connected_physics_verified=False,speedup_verified=False,physics_cpu_fallback=False,scope='Actual device contact selection, exact gather, traced original constraint equations; full-world proof is separate')
