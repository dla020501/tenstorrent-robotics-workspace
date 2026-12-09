"""Audit saved physical mass solves using independent triangular equations."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/mass-solve-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent mass solve audit')
    report=dict(passed=False,cases=[],connected_physics_verified=False,speedup_verified=False)
    try:
        sources={}
        for name in ('reference.json','native.json'):
            r=read_json(folder/name);assert r['passed'] and closed(r['sources_sha256']) and closed({str(folder/k):v for k,v in r['outputs_sha256'].items()})
            sources.update(r['sources_sha256']);sources.update({str(folder/k):v for k,v in r['outputs_sha256'].items()});sources[str(folder/name)]=digest(folder/name)
        assert [c['case'] for c in r['cases']]==list(range(33)) and r['recovery_verified']
        for i in range(33):
            with np.load(folder/f'case-{i}.npz') as a,np.load(folder/f'native-{i}.npz') as b:
                u=np.triu(a['upper'].astype(np.float64));rhs=a['rhs'].astype(np.float64);raw=b['raw'];out=b['actual'];matrix=u.T@u
                expected=np.linalg.solve(matrix,rhs)
                np.testing.assert_array_equal(raw[54:],np.zeros(10));np.testing.assert_array_equal(out,raw[:54].astype(np.float32))
                np.testing.assert_allclose(raw[:54],expected,rtol=1e-9,atol=1e-8)
                residual=np.linalg.norm(matrix@raw[:54]-rhs,np.inf)
                scale=max(1.,np.linalg.norm(matrix,np.inf)*np.linalg.norm(raw[:54],np.inf)+np.linalg.norm(rhs,np.inf))
                assert np.isfinite(residual) and residual/scale<1e-12
            report['cases'].append(dict(case=i,passed=True,relative_backward_error=float(residual/scale)))
        names=['zero-diagonal','negative-diagonal','nan-upper','inf-rhs'];assert [b['name'] for b in r['boundaries']]==names
        for name in names:
            with np.load(folder/f'native-boundary-{name}.npz') as a:assert a['raw'][54]==1 and np.isnan(a['actual']).all() and np.isnan(a['raw'][:54]).all()
        with np.load(folder/'native-recovery.npz') as a,np.load(folder/'native-32.npz') as b:
            for k in ('actual','raw'):np.testing.assert_array_equal(a[k],b[k])
        sources[str(Path(__file__))]=digest(__file__);report.update(passed=True,boundaries=4,recovery_verified=True,sources_sha256=sources)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('MASS_SOLVE_AUDIT_PASS',len(report['cases']))


if __name__=='__main__':audit()
