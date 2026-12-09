"""Six CPU/candidate latency trials, separate from historical NPU comparisons."""
import math
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live
from .mujoco_performance import summary

WORKLOADS=['initial-ground','actual-cad-g26']


def status(folder):
    folder=Path(folder)
    c,cr,n,a=(read_json(folder/name,{}) for name in ('contract.json','cpu.json','native.json','audit.json'))
    current=bool(c.get('passed') and c.get('verified_world')=='preconstraint-gather-connected-v1'
        and c.get('verified_physics_steps')==362 and c.get('order')==['candidate']*3
        and c.get('batch_size')==1 and c.get('warmup_steps')==4 and c.get('steps_per_trial')==32
        and c.get('native_trials_per_workload')==3 and c.get('cpu_trials_per_workload')==3
        and c.get('qpos_absolute_bound')==1e-4 and c.get('qvel_absolute_bound')==1e-3
        and closed(c.get('sources_sha256')) and c.get('files_sha256')
        and closed({str(folder/k):v for k,v in c['files_sha256'].items()})
        and [w.get('name') for w in c.get('workloads',[])]==WORKLOADS
        and all(closed({w['reference_file']:w['reference_sha256']}) for w in c['workloads']))
    cpu=bool(current and cr.get('passed') and cr.get('contract_sha256')==digest(folder/'contract.json')
        and [w.get('workload') for w in cr.get('workloads',[])]==WORKLOADS)
    for w in cr.get('workloads',[]):
        timing=w.get('timing',{});seconds=timing.get('trial_seconds',[])
        cpu=bool(cpu and len(seconds)==3 and all(math.isfinite(x) and x>0 for x in seconds)
            and summary(seconds,32)==timing and closed({str(folder/w['file']):w['output_sha256']}))
    count=0
    for i,row in enumerate(n.get('trials',[])):
        if not (current and i<6 and row.get('workload')==WORKLOADS[i//3] and row.get('sequence')==i%3
            and row.get('mode')=='candidate' and row.get('passed') and math.isfinite(row.get('seconds',math.inf)) and row['seconds']>0
            and len(row.get('steps',[]))==32 and Path(row.get('file','')).name==row.get('file')
            and closed({str(folder/row['file']):row['output_sha256']})
            and all(math.isfinite(row.get('errors',{}).get(k,math.inf)) and 0<=row['errors'][k]<c[k+'_absolute_bound'] for k in ('qpos','qvel'))):break
        storage,rows,kind,newton_rows=('ground',246,'original',246) if i<3 else ('full',37521,'packed64',228)
        if any((step.get('contact_storage'),step.get('constraint_rows'),step.get('newton_storage'),step.get('newton_constraint_rows'))!=(storage,rows,kind,newton_rows) for step in row['steps']):break
        if i>=3 and not any('g26' in step.get('active_groups',[]) for step in row['steps']):break
        count+=1
    native=bool(cpu and n.get('passed') and n.get('state')=='checked' and count==len(n.get('trials',[]))==6
        and n.get('numerical_agreement_verified') and n.get('physics_cpu_fallback') is False
        and n.get('contract_sha256')==digest(folder/'contract.json') and n.get('cpu_sha256')==digest(folder/'cpu.json'))
    verified=bool(native and a.get('passed') and a.get('state')=='checked' and a.get('independent_c_verified')
        and len(a.get('trials',[]))==6 and all(r.get('passed') for r in a['trials'])
        and a.get('native_sha256')==digest(folder/'native.json') and a.get('cpu_sha256')==digest(folder/'cpu.json')
        and a.get('contract_sha256')==digest(folder/'contract.json')
        and a.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_preconstraint_gather_timing_audit.py')
        and [w.get('workload') for w in a.get('workloads',[])]==WORKLOADS)
    workloads=[]
    if verified:
        for i,row in enumerate(a['trials']):
            actual=n['trials'][i]
            if any(row.get(k)!=actual.get(k) for k in ('workload','sequence','mode','errors','file','output_sha256')):
                verified=False;break
        for i,w in enumerate(a['workloads']):
            actual=summary([r['seconds'] for r in n['trials'][i*3:(i+1)*3]],32)
            expected_cpu=cr['workloads'][i]['timing'];ratio=expected_cpu['median_seconds']/actual['median_seconds']
            if w.get('native')!=actual or w.get('cpu')!=expected_cpu or w.get('cpu_seconds_over_npu_seconds')!=ratio:
                verified=False;break
            workloads.append(w)
    running=live(n,'tt_isaac.mujoco_preconstraint_gather_bench')
    return dict(source_current=current,cpu_verified=cpu,native_verified=native,measurement_verified=verified,
        state='checked' if verified else n.get('state','prepared' if current else 'pending'),
        native_trials_passed=count,expected_trials=6,workloads=workloads if verified else [],
        live=running,pid=n.get('pid') if running else None,error=n.get('error'),audit_error=a.get('error'),
        cpu_speedup_verified=bool(verified and all(w['cpu_seconds_over_npu_seconds']>1 for w in workloads)),
        physics_cpu_fallback=False,task_success=False,batch_size=1)
