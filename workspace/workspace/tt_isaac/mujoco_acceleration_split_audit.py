"""Saved original-force and independent mass-equation audit."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/acceleration-split-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent acceleration audit')
    report=dict(passed=False,cases=[],connected_physics_verified=False,speedup_verified=False)
    try:
        sources={}
        for name in ('reference.json','export.json','native-v3.json'):
            r=read_json(folder/name);assert r['passed'] and closed(r['sources_sha256']);sources.update(r['sources_sha256']);sources[str(folder/name)]=digest(folder/name)
            if 'outputs_sha256' in r:
                outputs={str(folder/k):v for k,v in r['outputs_sha256'].items()};assert closed(outputs);sources.update(outputs)
        assert r['trace_replays']==12 and r['trace_allocation_tracking'] and [v['case'] for v in r['cases']]==list(range(12))
        mass=DATA/'decplm/mujoco-adaptive/mass-solve-v1/audit.json';m=read_json(mass);assert m['passed'] and closed(m['sources_sha256']);sources.update(m['sources_sha256']);sources[str(mass)]=digest(mass)
        for i in range(12):
            with np.load(folder/f'case-{i}.npz') as a,np.load(folder/f'native-v3-case-{i}.npz') as b:
                np.testing.assert_allclose(b['force'],a['force'],rtol=1e-4,atol=1e-4)
                u=np.triu(a['upper'].astype(np.float64));expected=np.linalg.solve(u.T@u,b['force'].astype(np.float64))
                np.testing.assert_allclose(b['acceleration'],expected,rtol=1e-6,atol=1e-5)
                np.testing.assert_allclose(b['acceleration'],a['mjx_acceleration'],rtol=1e-4,atol=1e-4)
                errors={k:float(abs(b[k]-a[k]).max()) for k in ('force','acceleration')}
            report['cases'].append(dict(case=i,passed=True,errors=errors))
        sources[str(Path(__file__))]=digest(__file__);report.update(passed=True,sources_sha256=sources,trace_replays=12)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('ACCELERATION_SPLIT_AUDIT_PASS',len(report['cases']))


if __name__=='__main__':audit()
