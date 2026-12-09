"""Evidence for articulated batch16 only; no full-engine or speedup claim."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(root):
    root=Path(root);audit=read_json(root/'batch16-dynamics-trace-v2/audit.json',{})
    source=ROOT/'tt_isaac/mujoco_batch16_dynamics_audit.py'
    verified=bool(audit.get('passed') is True and audit.get('sources_sha256',{}).get(str(source))==digest(source) and closed(audit.get('sources_sha256')) and audit.get('batch_size')==16 and audit.get('environments')==160 and audit.get('distinct_cases')==72 and audit.get('captured_programs')==6 and audit.get('trace_replays')==[5]*6 and len(audit.get('records',[]))==2 and [r.get('mode') for r in audit['records']]==['eager','traced'] and all(r.get('bit_exact_batch4') is True and r.get('private_state_unchanged') is True and len(r.get('fields',[]))==36 for r in audit['records']))
    failures=[]
    for name in ('batch16-dynamics-v1','batch16-dynamics-trace-v1'):
        a=read_json(root/name/'native.json',{})
        failures.append(dict(attempt=name,state=a.get('state','missing'),error=a.get('error','').split('\n')[0]))
    return dict(articulated_verified=verified,batch_size=16,environments=160 if verified else 0,distinct_cases=72 if verified else 0,fields=36 if verified else 0,trace_allocation_tracking=verified,captured_programs=6 if verified else 0,trace_replays=[5]*6 if verified else [],bit_exact_batch4=verified,failed_attempts=failures,complete_batched_physics_verified=False,trajectory_verified=False,measurement_verified=False,cpu_speedup_verified=False,scope='Articulated dynamics only; batch16 contacts, constraints, integration trajectories and throughput pending')
