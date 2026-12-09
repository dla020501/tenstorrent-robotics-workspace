"""Persistent-state component proof never implies a complete batch simulator."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-integrator-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native.json',{})
    schedule=[(b,kind,index) for b in (4,16) for kind,index in [*[('fixture',s) for s in range(0,88,b)],*[('persistent',s) for s in range(64)]]]
    auditor=ROOT/'tt_isaac/mujoco_batch_integrator_audit.py'
    verified=bool(a.get('passed') and a.get('independent_original_c_verified') and a.get('direct_state_handoff_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('batch_sizes')==[4,16] and a.get('environments')==1464 and a.get('fixture_environments')==184 and a.get('persistent_environments')==1280 and a.get('persistent_steps_per_batch')==64 and a.get('unreset_environment_checks')==20 and [(r.get('batch_size'),r.get('kind'),r.get('index')) for r in a.get('records',[])]==schedule and all(r.get('passed') and r.get('independent_c_verified') for r in a['records']))
    return dict(integration_kinematics_verified=verified,state='checked' if verified else n.get('state','pending'),environments=1464 if verified else 0,batch_sizes=[4,16] if verified else [],persistent_steps_per_batch=64 if verified else 0,unreset_environment_checks=20 if verified else 0,maximum_state_error=max((r['maximum_state_error'] for r in a['records']),default=0.) if verified else None,maximum_fk_error=max((r['maximum_fk_error'] for r in a['records']),default=0.) if verified else None,live=live(n,'tt_isaac.mujoco_batch_integrator_native'),error=n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Original fixture implicit accelerations; device FP64 integration, selective reset and direct kinematics handoff; full dynamics/collision/throughput unverified')
