"""Separate host scalar, chip flag and connected-trajectory evidence."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(folder):
    folder=Path(folder)
    r,n,a=(read_json(folder/name,{}) for name in ('reference.json','native.json','audit.json'))
    cpu=bool(r.get('passed') and closed(r.get('sources_sha256')) and r.get('pairs')==2402 and r.get('groups')==185
        and [c.get('case') for c in r.get('cases',[])]==list(range(430))
        and all(c.get('passed') for c in r['cases']) and len(r.get('boundaries',[]))==3
        and all(c.get('passed') for c in r['boundaries'])
        and closed({c['file']:c['sha256'] for c in r['cases']})
        and r.get('metadata_sha256')==digest(folder/'metadata.npz'))
    native=bool(cpu and n.get('passed') and n.get('state')=='checked' and closed(n.get('sources_sha256'))
        and n.get('trace_allocation_tracking') and n.get('trace_replays')==434
        and n.get('physics_cpu_fallback') is False and n.get('invalid_input_recovery_verified')
        and [c.get('case') for c in n.get('cases',[])]==list(range(430))
        and all(c.get('passed') for c in n['cases']) and len(n.get('boundaries',[]))==3
        and all(c.get('passed') for c in n['boundaries'])
        and n.get('outputs_sha256') and closed({str(folder/k):v for k,v in n['outputs_sha256'].items()})
        and a.get('passed') and closed(a.get('sources_sha256'))
        and a['sources_sha256'].get(str(ROOT/'tt_isaac/mujoco_broadphase_fused_audit.py'))==digest(ROOT/'tt_isaac/mujoco_broadphase_fused_audit.py')
        and [c.get('case') for c in a.get('cases',[])]==list(range(430)) and all(c.get('passed') for c in a['cases'])
        and a.get('invalid_inputs_verified')==3 and a.get('invalid_input_recovery_verified'))
    running=live(n,'tt_isaac.mujoco_broadphase_fused_native')
    return dict(cpu_verified=cpu,native_verified=native,state=n.get('state','prepared' if cpu else 'pending'),
        native_cases=len(n.get('cases',[])),expected_cases=430,pairs=2402,groups=185,
        live=running,pid=n.get('pid') if running else None,error=n.get('error'),
        connected_physics_verified=False,speedup_verified=False)
