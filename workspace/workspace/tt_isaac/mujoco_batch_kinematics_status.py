"""Independent batched kinematics evidence, separate from complete physics."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-kinematics-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native-v2.json',{})
    expected=[(b,start,[(start+i)%145 for i in range(b)]) for b in (4,16) for start in range(0,145,b)]
    auditor=ROOT/'tt_isaac/mujoco_batch_kinematics_audit.py'
    verified=bool(a.get('passed') and a.get('independent_original_c_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('environments')==308 and a.get('distinct_cases')==145 and a.get('batch_sizes')==[4,16] and [(r.get('batch_size'),r.get('start'),r.get('cases')) for r in a.get('batches',[])]==expected and all(r.get('passed') and r.get('independent_c_verified') for r in a['batches']))
    failed=read_json(folder/'native.json',{})
    return dict(kinematics_verified=verified,state='checked' if verified else n.get('state','pending'),environments=308 if verified else 0,distinct_cases=145 if verified else 0,batch_sizes=[4,16] if verified else [],maximum_raw_error=max((r['maximum_raw_error'] for r in a['batches']),default=0.) if verified else None,live=live(n,'tt_isaac.mujoco_batch_kinematics_native_v2'),error=n.get('error'),prior_attempt_error=failed.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Original FP64 kinematics on device RISC cores from independent private states; complete dynamics/integration/collision and throughput remain unverified')
