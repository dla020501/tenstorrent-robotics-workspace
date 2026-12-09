"""37 CAD-group batch evidence, separate from complete collision assembly."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(root):
    root=Path(root);folder=root/'batch-cad-v1';a=read_json(folder/'audit.json',{});n=read_json(folder/'native.json',{})
    groups=[]
    for name in ('cad-extended-scene-v1','nativeccd-noc-scene-v1','cad-legacy-scene-v1'):
        rows=read_json(root/name/'native.json',{}).get('cases',[])
        groups.extend((g,sum(r['group']==g for r in rows)) for g in dict.fromkeys(r['group'] for r in rows))
    expected=[(b,g,start,[(start+e)%count for e in range(b)]) for b in (4,16) for g,count in groups for start in (range(0,count,4) if b==4 else [0])]
    auditor=ROOT/'tt_isaac/mujoco_batch_cad_audit.py'
    verified=bool(a.get('passed') and a.get('independent_original_c_verified') and closed(a.get('sources_sha256')) and a.get('sources_sha256',{}).get(str(auditor))==digest(auditor) and len(groups)==37 and a.get('groups')==37 and a.get('batch_sizes')==[4,16] and a.get('environments')==2200 and a.get('pair_cases')==57172 and a.get('contacts')==677 and a.get('families')==['plane','additional','convex'] and [(r.get('batch_size'),r.get('group'),r.get('start'),r.get('cases')) for r in a.get('records',[])]==expected and all(r.get('passed') and r.get('independent_original_c_verified') for r in a['records']))
    return dict(cad_contacts_verified=verified,state='checked' if verified else n.get('state','pending'),groups=37 if verified else 0,batch_sizes=[4,16] if verified else [],environments=2200 if verified else 0,pair_cases=57172 if verified else 0,contacts=677 if verified else 0,live=live(n,'tt_isaac.mujoco_batch_cad_native'),error=n.get('error'),physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='37 CAD groups on finite original geometry fixtures; candidate filtering/full contact assembly, remaining collision providers and full physics/throughput unverified')
