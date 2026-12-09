"""Seven original collision groups; independent of full batch physics."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-legacy-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native.json',{})
    counts=[23,23,23,22,22,36,20,1,1]
    expected=[(b,j,s,[(s+e)%count for e in range(b)]) for b in (4,16) for j,count in enumerate(counts) for s in range(0,count,b)]
    witnesses=[dict(batch_size=b,minimum=k,actual=k) for b in (4,16) for k in (8,9)]
    auditor=ROOT/'tt_isaac/mujoco_batch_legacy_audit.py'
    verified=bool(a.get('passed') and a.get('independent_original_c_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('groups')==['g0','g14','g15','g21','g29','g30','g31'] and a.get('batch_sizes')==[4,16] and a.get('environments')==456 and a.get('pair_cases')==26192 and a.get('contacts')==14489 and a.get('capacity_witnesses')==witnesses and [(r.get('batch_size'),r.get('job'),r.get('start'),r.get('cases')) for r in a.get('records',[])]==expected and all(r.get('passed') and r.get('independent_original_c_verified') for r in a['records']))
    return dict(contacts_verified=verified,state='checked' if verified else n.get('state','pending'),groups=7 if verified else 0,environments=456 if verified else 0,pair_cases=26192 if verified else 0,contacts=14489 if verified else 0,batch_sizes=[4,16] if verified else [],capacity_witnesses=witnesses if verified else [],live=live(n,'tt_isaac.mujoco_batch_legacy_native'),error=n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Plane-box, full 50-slot box-box and five mesh groups; remaining sphere groups/full contact assembly/dynamics/throughput unverified')
