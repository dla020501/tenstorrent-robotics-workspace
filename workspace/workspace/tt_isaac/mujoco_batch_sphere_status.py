"""Original analytic sphere component evidence, not full batch simulation."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    folder=Path(root)/'batch-sphere-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native.json',{})
    expected=[(b,f,s,[(s+e)%442 for e in range(b)]) for b in (4,16) for f in ('plane','box') for s in range(0,442,b)]
    auditor=ROOT/'tt_isaac/mujoco_batch_sphere_audit.py'
    verified=bool(a.get('passed') and a.get('independent_original_c_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and a.get('groups')==['g5','g19'] and a.get('batch_sizes')==[4,16] and a.get('environments')==1784 and a.get('pair_cases')==133800 and a.get('contacts')==6680 and a.get('boundary_environments')==48 and [(r.get('batch_size'),r.get('family'),r.get('start'),r.get('cases')) for r in a.get('records',[])]==expected and all(r.get('passed') and r.get('independent_original_c_verified') for r in a['records']))
    return dict(contacts_verified=verified,state='checked' if verified else n.get('state','pending'),groups=['g5','g19'] if verified else [],environments=1784 if verified else 0,pair_cases=133800 if verified else 0,contacts=6680 if verified else 0,boundary_environments=48 if verified else 0,batch_sizes=[4,16] if verified else [],live=live(n,'tt_isaac.mujoco_batch_sphere_native'),error=n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Original analytic plane-sphere/sphere-box contacts; full collision filtering/assembly, dynamics and throughput unverified')
