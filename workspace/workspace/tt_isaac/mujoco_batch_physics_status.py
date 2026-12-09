"""Batch milestones are components, never evidence of complete batched physics."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    root=Path(root);contact=root/'batch-contacts-v1';constraint=root/'batch-constraints-v2'
    a=read_json(contact/'audit.json',{});c=read_json(constraint/'audit.json',{});n=read_json(constraint/'native.json',{});old=read_json(root/'batch-constraints-v1/reference.json',{})
    def current(record,auditor):
        p=ROOT/'tt_isaac'/auditor
        return bool(record.get('passed') and closed(record.get('sources_sha256')) and record.get('sources_sha256',{}).get(str(p))==digest(p))
    contact_ok=bool(current(a,'mujoco_batch_contacts_audit.py') and a.get('batch_sizes')==[4,16] and a.get('environments')==184 and len(a.get('files',[]))==22 and all(r.get('passed') for r in a['files']) and a.get('independent_environment_isolation_verified'))
    expected=[(s,[(s+e)%33 for e in range(4)]) for s in range(0,33,4)]
    constraint_ok=bool(contact_ok and current(c,'mujoco_batch_constraints_audit.py') and c.get('batch_size')==4 and c.get('environments')==36 and c.get('distinct_cases')==33 and c.get('trace_replays')==9 and c.get('original_full_constraint_rows_verified') and [(b.get('start'),b.get('cases')) for b in c.get('batches',[])]==expected and all(b.get('passed') for b in c['batches']))
    return dict(contact_packing_verified=contact_ok,contact_batch_sizes=[4,16] if contact_ok else [],contact_environments=184 if contact_ok else 0,constraint_pipeline_verified=constraint_ok,constraint_batch_size=4,constraint_environments=36 if constraint_ok else 0,constraint_state='checked' if constraint_ok else n.get('state','pending'),constraint_live=live(n,'tt_isaac.mujoco_batch_constraints_native'),constraint_error=n.get('error'),prior_cpu_attempt_error=old.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,task_success=False,remaining=['batched collision geometry','complete articulated dynamics and state handoff','implicit integration and state reset','continuous original-C validation','full-step CPU-relative throughput'],scope='Nominal full-scene contact packing and constraints only; articulated-core batching is separately recorded')
