"""Full state-derived batch snapshot/trajectory gates, separate from speedup."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-world-v1';a=read_json(folder/'audit.json',{});c=read_json(folder/'continuous-v2-audit.json',{});n=read_json(folder/'continuous-v2.json',{})
    def valid(record,source):
        p=ROOT/'tt_isaac'/source
        return bool(record.get('passed') and record.get('state')=='checked' and record.get('independent_original_c_verified') and record.get('sources_sha256',{}).get(str(p))==digest(p) and closed(record.get('sources_sha256')))
    order=[pose*4+variant for variant in range(4) for pose in range(18)]
    snapshot=bool(valid(a,'mujoco_batch_world_audit.py') and a.get('snapshot_physics_verified') and a.get('environments')==72 and a.get('original_states')==18 and a.get('applied_force_variants')==4 and [r.get('cases') for r in a.get('records',[])]==[order[s:s+4] for s in range(0,72,4)] and all(r.get('passed') and len(r.get('errors',[]))==4 and all(e.get('passed') and e.get('qpos',1)<1e-4 and e.get('qvel',1)<1e-3 for e in r['errors']) for r in a['records']))
    continuous=bool(snapshot and valid(c,'mujoco_batch_world_continuous_v2.py') and c.get('continuous_physics_verified') and c.get('steps')==64 and c.get('environments')==256 and c.get('forced_switch_steps')==[8,16,32] and [r.get('step') for r in c.get('records',[])]==list(range(64)) and all(r.get('passed') and len(r.get('errors',[]))==4 and all(e.get('passed') and e.get('qpos',1)<1e-4 and e.get('qvel',1)<1e-3 for e in r['errors']) for r in c['records']))
    failed=[]
    for file in ('native.json','native-v2.json'):
        r=read_json(Path(root)/'batch-dynamics-v1'/file,{})
        if r.get('state')=='failed':failed.append(dict(file=file,error=r.get('error'),scope='Unconstrained intermediate acceleration conservative budget; preserved separately from full-step state accuracy'))
    old=read_json(folder/'continuous.json',{})
    return dict(previous_continuous_failure=old.get('error') if old.get('state')=='failed' else None,snapshot_physics_verified=snapshot,continuous_physics_verified=continuous,state='checked' if continuous else c.get('state',n.get('state','pending')),snapshot_environments=72 if snapshot else 0,original_states=18 if snapshot else 0,applied_force_variants=4 if snapshot else 0,continuous_environments=256 if continuous else 0,continuous_steps=64 if continuous else 0,maximum_snapshot_qpos_error=a.get('maximum_qpos_error') if snapshot else None,maximum_snapshot_qvel_error=a.get('maximum_qvel_error') if snapshot else None,maximum_continuous_qpos_error=c.get('maximum_qpos_error'),maximum_continuous_qvel_error=c.get('maximum_qvel_error'),failed_intermediate_attempts=failed,live=live(n,'tt_isaac.mujoco_batch_world_continuous_v2'),error=c.get('error') or n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='State-derived kinematics/dynamics/collision/Newton/implicit integration; eager execution only, broader trajectories/tracing/throughput and original task success pending')
