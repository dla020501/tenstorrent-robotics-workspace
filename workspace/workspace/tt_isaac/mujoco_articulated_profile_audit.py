"""Independent endpoint and accounting checks for two synchronized diagnostics."""
import math
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/batch-world-articulated-exact-timing-v1';path=folder/'profile-audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    sources={str(Path(__file__)):digest(__file__)};results=[]
    for name in ('profile','detail-profile'):
        p=folder/(name+'.json');a=read_json(p)
        assert a['passed'] and a['state']=='checked' and closed(a['sources_sha256']) and a['steps']==64 and a['batch_size']==4 and a['trace_allocation_tracking']
        sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
        with np.load(folder/(name+'-final.npz')) as z:state=z['state'].copy()
        with np.load(folder/'cpu-serial-0.npz') as z:cpu=z['state'].copy()
        assert state.shape==cpu.shape==(4,112) and np.isfinite(state).all()
        pos=float(abs(state[:,:57]-cpu[:,:57]).max());vel=float(abs(state[:,57:111]-cpu[:,57:111]).max())
        assert pos<1e-4 and vel<1e-3 and pos==a['maximum_qpos_error'] and vel==a['maximum_qvel_error']
        np.testing.assert_allclose(state[:,-1],cpu[:,-1],rtol=0,atol=1e-15)
        phases=a['phases'];assert len(phases)==14
        for key,r in {**phases,**a.get('nested_phases',{})}.items():
            assert len(r['samples'])==r['calls'] and r['calls']>0 and all(math.isfinite(x) and x>0 for x in r['samples'])
            assert sum(r['samples'])==r['seconds']
            assert r['seconds']/r['calls']==r.get('mean_call_seconds',r.get('mean_batch_step_seconds'))
            if key in phases:assert r['calls']==64
        whole=a['whole_seconds'];accounted=sum(v['seconds'] for v in phases.values())
        assert math.isfinite(whole) and 0<accounted<=whole and a['unattributed_seconds']==whole-accounted
        results.append(dict(name=name,whole_seconds=whole,dominant=sorted([dict(name=k,seconds=v['seconds'],fraction=v['seconds']/whole) for k,v in phases.items()],key=lambda x:-x['seconds']),maximum_qpos_error=pos,maximum_qvel_error=vel))
    write_json(path,dict(passed=True,sources_sha256=sources,records=results,checked_at=now(),cpu_speedup_verified=False,scope='Two endpoint-checked diagnostic runs; nested timings overlap parents and include synchronization/host overhead, not throughput'))
    print('ARTICULATED_PROFILE_AUDIT_PASS',[(r['name'],r['whole_seconds']) for r in results])

if __name__=='__main__':audit()
