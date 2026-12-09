"""Current full-scene v6 latency measurements, separate from old benchmarks."""
import math
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live
from .mujoco_performance import summary

ORDER=['original','packed','packed','original','original','packed']
WORKLOADS=['initial-ground','actual-cad-g26']


def status(folder):
    folder=Path(folder)
    c,cr,n,a=(read_json(folder/name,{}) for name in ('contract.json','cpu.json','native.json','audit.json'))
    current=bool(c.get('passed') and c.get('verified_world')=='preconstraint-connected-v2' and c.get('verified_physics_steps')==362
        and c.get('order')==ORDER and c.get('batch_size')==1 and c.get('warmup_steps')==4
        and c.get('steps_per_trial')==32 and c.get('native_trials_per_workload')==6 and c.get('cpu_trials_per_workload')==3
        and c.get('qpos_absolute_bound')==1e-4 and c.get('qvel_absolute_bound')==1e-3
        and c.get('full_solver_rows')==37521 and c.get('ground_solver_rows')==246 and c.get('full_observer_rows')==37521
        and closed(c.get('sources_sha256')) and [w.get('name') for w in c.get('workloads',[])]==WORKLOADS
        and closed({str(folder/k):v for k,v in c.get('files_sha256',{}).items()})
        and all(closed({w.get('reference_file',''):w.get('reference_sha256')}) for w in c.get('workloads',[])))
    cpu=bool(current and cr.get('passed') and cr.get('contract_sha256')==digest(folder/'contract.json')
        and [w.get('workload') for w in cr.get('workloads',[])]==WORKLOADS)
    for row in cr.get('workloads',[]):
        name=row.get('file','')
        cpu=bool(cpu and Path(name).name==name and closed({str(folder/name):row.get('output_sha256')})
            and len(row.get('timing',{}).get('trial_seconds',[]))==3
            and all(math.isfinite(t) and t>0 for t in row['timing']['trial_seconds']))
        if cpu:cpu=summary(row['timing']['trial_seconds'],32)==row['timing']
    trials=[]
    for index,row in enumerate(n.get('trials',[])):
        name=row.get('file','');sequence=index%6;workload=WORKLOADS[index//6] if index<12 else None
        valid=bool(cpu and n.get('contract_sha256')==digest(folder/'contract.json') and n.get('cpu_sha256')==digest(folder/'cpu.json')
            and row.get('passed') and row.get('workload')==workload and row.get('sequence')==sequence and row.get('mode')==ORDER[sequence]
            and math.isfinite(row.get('seconds',math.inf)) and 0<row['seconds']<math.inf and len(row.get('steps',[]))==32
            and Path(name).name==name and closed({str(folder/name):row.get('output_sha256')})
            and all(math.isfinite(row.get('errors',{}).get(k,math.inf)) and 0<=row['errors'][k]<c[k+'_absolute_bound'] for k in ('qpos','qvel')))
        if not valid:break
        storage='ground' if workload=='initial-ground' else 'full'
        row_count=246 if storage=='ground' else 37521
        if any((s.get('contact_storage'),s.get('constraint_rows'))!=(storage,row_count) for s in row['steps']):break
        if workload=='actual-cad-g26' and not any('g26' in s.get('active_groups',[]) for s in row['steps']):break
        expected_newton=228 if workload=='actual-cad-g26' and row['mode']=='packed' else row_count
        expected_kind='packed64' if expected_newton==228 else 'original'
        if any((s.get('newton_storage'),s.get('newton_constraint_rows'))!=(expected_kind,expected_newton) for s in row['steps']):break
        trials.append(row)
    native=bool(cpu and n.get('passed') and n.get('state')=='checked' and n.get('physics_cpu_fallback') is False
        and n.get('numerical_agreement_verified') and len(trials)==len(n.get('trials',[]))==12)
    verified=bool(native and a.get('passed') and a.get('state')=='checked' and a.get('independent_c_verified')
        and a.get('native_sha256')==digest(folder/'native.json') and a.get('cpu_sha256')==digest(folder/'cpu.json')
        and a.get('contract_sha256')==digest(folder/'contract.json')
        and a.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_preconstraint_timing_audit.py')
        and len(a.get('trials',[]))==12 and all(r.get('passed') for r in a['trials'])
        and [w.get('workload') for w in a.get('workloads',[])]==WORKLOADS)
    if verified:
        for wi,w in enumerate(a['workloads']):
            rows=trials[wi*6:(wi+1)*6]
            original=summary([r['seconds'] for r in rows if r['mode']=='original'],32)
            packed=summary([r['seconds'] for r in rows if r['mode']=='packed'],32)
            ct=cr['workloads'][wi]['timing']
            verified=bool(verified and w.get('original')==original and w.get('packed')==packed and w.get('cpu')==ct
                and w.get('npu_original_seconds_over_packed_seconds')==original['median_seconds']/packed['median_seconds']
                and w.get('cpu_seconds_over_npu_seconds')==ct['median_seconds']/packed['median_seconds'])
    running=live(n,'tt_isaac.mujoco_preconstraint_bench')
    return dict(source_current=current,cpu_verified=cpu,native_trials_passed=len(trials),expected_trials=12,
        measurement_verified=verified,state='checked' if verified else 'awaiting-independent-c-audit' if native else n.get('state','prepared' if c else 'pending'),
        live=running,pid=n.get('pid') if running else None,error=n.get('error',a.get('error')),
        workloads=a.get('workloads',[]) if verified else [],cpu_workloads=cr.get('workloads',[]) if cpu else [],
        cpu_speedup_verified=bool(verified and all(w.get('cpu_seconds_over_npu_seconds',0)>1 for w in a['workloads'])),
        batch_size=1,physics_cpu_fallback=False,task_success=False,
        scope='Matched original full scene: 2 held-control windows, ABBAAB original/packed, 32timed+4warmup; final device sync included, startup/reset/policy/render/readback excluded; not batch throughput')
