"""Compare event-driven original C coverage with the 56 installed provider contracts."""
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-v1';path=folder/'coverage.json';r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256'])
    if path.exists():raise FileExistsError('Preserve control coverage')
    sources={**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json'),str(Path(__file__)):digest(__file__)};supported={'g0','g14','g5','g19'}
    p=root/'cad-extended-scene-v1/contract.json';sources[str(p)]=digest(p);supported.update(g['group'] for g in read_json(p)['groups'])
    for name in ('nativeccd-noc-scene-v1','cad-legacy-scene-v1','nativeccd-scene-v1','nativeccd-box-scene-v1'):
        p=root/name/'contract.json';sources[str(p)]=digest(p);supported.update(g['group'] for g in read_json(p)['cases'])
    for name in ('batch-extra-contacts-v1','batch16-extra-contacts-v1'):
        p=root/name/'reference.json';sources[str(p)]=digest(p);supported.update(g['group'] for g in read_json(p)['groups'])
    assert len(supported)==56;missing=set(r['active_groups'])-supported;assert missing=={'g93'};schema=read_json(DATA/'decplm/runtime/schema.json')
    write_json(path,dict(passed=True,sources_sha256=sources,missing_groups={g:dict(schema=next(s for s in schema['groups'] if s['id']==g),witnesses=[dict(environment=row['lane'],step=row['step']) for row in r['coverage'] if g in row['groups']]) for g in missing},checked_at=now()));print('CONTROL_REQUIRED_PROVIDERS',missing)

if __name__=='__main__':main()
