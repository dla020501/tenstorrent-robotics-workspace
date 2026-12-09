"""Batched implicit and state-handoff evidence, separate from full dynamics."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(root):
    folder=Path(root)/'batch-implicit-v1';a=read_json(folder/'audit.json',{});h=read_json(folder/'handoff-audit.json',{})
    def valid(record,source):
        p=ROOT/'tt_isaac'/source
        return bool(record.get('passed') and record.get('state')=='checked' and record.get('independent_original_c_verified') and record.get('sources_sha256',{}).get(str(p))==digest(p) and closed(record.get('sources_sha256')))
    schedule=[(b,s,[(s+e)%92 for e in range(b)]) for b in (4,16) for s in range(0,92,b)]
    boundaries=[(b,k) for b in (4,16) for k in ('baseline','singular','mass-nan','moment-inf','smooth-nan','constraint-inf','recovery')]
    implicit=bool(valid(a,'mujoco_batch_implicit_audit.py') and a.get('environments')==188 and a.get('distinct_original_inputs')==92 and a.get('invalid_cases')==10 and a.get('unaffected_and_recovery_checks')==110 and [(r.get('batch_size'),r.get('start'),r.get('cases')) for r in a.get('records',[])]==schedule and [(r.get('batch_size'),r.get('kind')) for r in a.get('boundaries',[])]==boundaries and all(r.get('passed') and r.get('independent_original_c_verified') for r in [*a['records'],*a['boundaries']]))
    schedule=[(b,s,[(s+e)%88 for e in range(b)]) for b in (4,16) for s in range(0,88,b)]
    handoff=bool(implicit and valid(h,'mujoco_batch_implicit_handoff.py') and h.get('environments')==184 and h.get('distinct_original_inputs')==88 and [(r.get('batch_size'),r.get('start'),r.get('cases')) for r in h.get('records',[])]==schedule and all(r.get('passed') for r in h['records']))
    return dict(implicit_verified=implicit,state_handoff_verified=handoff,state='checked' if implicit and handoff else 'pending',environments=188 if implicit else 0,distinct_inputs=92 if implicit else 0,batch_sizes=[4,16] if implicit else [],invalid_cases=10 if implicit else 0,isolation_recovery_checks=110 if implicit else 0,handoff_environments=184 if handoff else 0,maximum_raw_error=a.get('maximum_raw_error') if implicit else None,maximum_state_error=h.get('maximum_state_error') if handoff else None,physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,error=a.get('error') or h.get('error'),scope='Actual implicit acceleration -> integration -> FK; mass/moment/force inputs remain fixtures, full dynamics and continuous throughput unverified')
