"""Read instrumented stage costs without confusing them with paired timing."""
import math
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(folder):
    folder=Path(folder);r=read_json(folder/'profile.json',{});c=read_json(folder/'contract.json',{})
    current=bool(r.get('sources_sha256') and closed(r['sources_sha256'])
        and r.get('contract_sha256')==digest(folder/'contract.json') and r.get('steps')==8 and r.get('warmup_steps')==4)
    verified=bool(current and r.get('passed') and r.get('state')=='checked' and r.get('numerical_agreement_verified')
        and r.get('physics_cpu_fallback') is False and [w.get('workload') for w in r.get('workloads',[])]==['initial-ground','actual-cad-g26'])
    workloads=[]
    for row in r.get('workloads',[]):
        name=row.get('file','');valid=bool(row.get('passed') and Path(name).name==name and closed({str(folder/name):row.get('output_sha256')})
            and len(row.get('steps',[]))==8 and row.get('programs')
            and math.isfinite(row.get('instrumented_loop_seconds',math.inf)) and row['instrumented_loop_seconds']>0
            and all(math.isfinite(row.get('errors',{}).get(k,math.inf)) and 0<=row['errors'][k]<c.get(k+'_absolute_bound',0) for k in ('qpos','qvel')))
        for p in row.get('programs',{}).values():
            valid=bool(valid and isinstance(p.get('calls'),int) and p['calls']>0
                and math.isfinite(p.get('synchronized_seconds',math.inf)) and p['synchronized_seconds']>=0)
        verified=bool(verified and valid)
        if valid:workloads.append(row)
    running=live(r,'tt_isaac.mujoco_broadphase_fused_profile')
    return dict(verified=verified,source_current=current,state='checked' if verified else r.get('state','pending'),
        live=running,pid=r.get('pid') if running else None,error=r.get('error'),
        workloads=workloads if verified else [],completed_workloads=len(workloads),expected_workloads=2,
        speedup_verified=False,task_success=False,scope='Instrumented diagnostic with extra synchronizations; separate from paired latency and utilization')
