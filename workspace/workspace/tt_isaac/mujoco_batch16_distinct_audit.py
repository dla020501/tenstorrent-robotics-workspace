"""Close sixteen-distinct-state evidence and original forced-routing trace accounting."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-distinct-v5';path=folder/'proof.json';n=read_json(folder/'native.json');a=read_json(folder/'audit.json')
    if path.exists():raise FileExistsError('Preserve distinct trajectory proof')
    assert n['passed'] and a['passed'] and closed(n['sources_sha256']) and closed(a['sources_sha256'])
    assert n['initial_cases']==list(range(0,64,4)) and n['trace_allocation_tracking'] and not n['physics_cpu_fallback'] and a['independent_original_c_verified'] and a['maximum_qpos_error']<1e-4 and a['maximum_qvel_error']<1e-3
    sources={**a['sources_sha256'],str(folder/'audit.json'):digest(folder/'audit.json'),str(Path(__file__)):digest(__file__)}
    p=root/'private-actuation-v1/audit.json';force=read_json(p);assert force['passed'] and closed(force['sources_sha256']);sources.update(force['sources_sha256']);sources[str(p)]=digest(p)
    p=root/'batch16-extra-contacts-v1/audit.json';extra=read_json(p);assert extra['passed'] and closed(extra['sources_sha256']);sources.update(extra['sources_sha256']);sources[str(p)]=digest(p)
    initial=[]
    for case in n['initial_cases']:
        with np.load(root/'batch-dynamics-v1'/f'case-{case}.npz') as z:initial.append(np.r_[z['input_qpos'],z['input_qvel']].tobytes())
    assert len(set(initial))==16
    compact=rounds=full=full_iterations=0
    assert [r['step'] for r in n['records']]==list(range(64))
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:
            assert z['state'].shape==(16,112) and np.isfinite(z['state']).all() and z['groups'].shape==(16,185) and np.isin(z['groups'],[0,1]).all()
            mask=z['full_mask'].astype(bool);counts=z['iterations'];assert np.all((counts>=1)&(counts<=50))
            wanted=[0,1,0,0]*4 if row['step']==8 else [1]*16 if row['step']==16 else [1,0,0,1]*4 if row['step']==32 else None
            assert row['forced']==wanted
            if wanted is not None:assert np.all(mask[np.asarray(wanted,dtype=bool)])
            full+=int(mask.sum());full_iterations+=int(counts[mask].sum())
            if not mask.all():compact+=1;rounds+=int(counts[~mask].max())
    assert n['trace_replays']==[64]*6+[compact,rounds,full,full_iterations]
    failures=[]
    for version in (1,2,3,4):
        old=root/f'batch16-distinct-v{version}';file='native.json' if version==1 else 'audit.json';p=old/file;v=read_json(p);assert not v['passed'] and v['state']=='failed';sources[str(p)]=digest(p);failures.append(dict(version=version,error=v['error'],maximum_qvel_error=v.get('maximum_qvel_error')))
    write_json(path,dict(passed=True,sources_sha256=sources,batch_size=16,steps=64,environments=1024,distinct_initial_states=16,independent_original_c_verified=True,maximum_qpos_error=a['maximum_qpos_error'],maximum_qvel_error=a['maximum_qvel_error'],providers=56,added_groups=extra['groups'],provider_environments=extra['environments'],provider_pair_cases=extra['pair_cases'],private_actuation_verified=True,actuation_environments=1280,trace_allocation_tracking=True,trace_replays=n['trace_replays'],prior_failures=failures,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Sixteen distinct original states for 64 steps with fixed original controls and forced full-solver switches; broader event/policy coverage and new-path throughput are separate',checked_at=now()))
    print('DISTINCT_WORLD_PROOF_PASS',n['trace_replays'])

if __name__=='__main__':main()
