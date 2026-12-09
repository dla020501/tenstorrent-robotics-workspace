"""Original-contact gate for five additional batch trajectory providers."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(root):
    folder=Path(root)/'batch-extra-contacts-v1';a=read_json(folder/'audit.json',{});groups=['g32','g41','g42','g80','g92'];p=ROOT/'tt_isaac/mujoco_batch_extra_audit.py'
    expected=[(b,g,s,[(s+e)%257 for e in range(b)]) for b in (4,16) for g in groups for s in range(0,257,b)]
    verified=bool(a.get('passed') and a.get('independent_original_c_verified') and a.get('groups')==groups and a.get('environments')==2660 and a.get('pair_cases')==73416 and a.get('contacts')==186 and a.get('loaded_witnesses')==10 and a.get('batch_sizes')==[4,16] and [(r.get('batch_size'),r.get('group'),r.get('start'),r.get('cases')) for r in a.get('records',[])]==expected and all(r.get('passed') for r in a['records']) and a.get('sources_sha256',{}).get(str(p))==digest(p) and closed(a.get('sources_sha256')))
    return dict(contacts_verified=verified,state='checked' if verified else 'pending',groups=groups if verified else [],environments=2660 if verified else 0,pair_cases=73416 if verified else 0,contacts=186 if verified else 0,loaded_witnesses=10 if verified else 0,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Five additional original contact groups on 256 C trajectory geometries and one loaded witness each; full continuous integration validated separately')
