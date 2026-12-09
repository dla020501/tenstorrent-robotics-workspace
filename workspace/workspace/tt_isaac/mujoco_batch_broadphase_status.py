"""Complete candidate-pair evidence, without claiming contact generation."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-broadphase-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native.json',{})
    schedule=[(b,kind,i) for b in (4,16) for kind,i in [*[('fixture',s) for s in range(0,430,b)],*[('invalid',s) for s in range(6)],('recovery',0),*[('kinematics',s) for s in range(0,145,b)]]]
    auditor=ROOT/'tt_isaac/mujoco_batch_broadphase_audit.py'
    verified=bool(a.get('passed') and a.get('independent_broadphase_verified') and a.get('original_c_kinematics_handoff_verified') and a.get('invalid_environment_isolation_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('batch_sizes')==[4,16] and a.get('environments')==1312 and a.get('fixture_environments')==864 and a.get('kinematics_environments')==308 and a.get('boundary_recovery_environments')==140 and a.get('invalid_inputs')==12 and a.get('trace_replays')==149 and [(r.get('batch_size'),r.get('kind'),r.get('index')) for r in a.get('records',[])]==schedule and all(r.get('passed') and r.get('independent_verified') for r in a['records']))
    return dict(broadphase_verified=verified,state='checked' if verified else n.get('state','pending'),environments=1312 if verified else 0,batch_sizes=[4,16] if verified else [],kinematics_environments=308 if verified else 0,invalid_inputs=12 if verified else 0,trace_replays=149 if verified else 0,live=live(n,'tt_isaac.mujoco_batch_broadphase_native'),error=n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='All 2402 candidate pairs and 185 groups per environment; direct device kinematics handoff. Narrowphase contact generation, complete dynamics and throughput remain unverified')
