"""Independent raw-array and linear-equation audit of device directions."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/ground-newton-split-v1';path=folder/'audit-direction.json'
    if path.exists():raise FileExistsError('Preserve direction audit')
    r=read_json(folder/'reference.json');n=read_json(folder/'native-direction.json')
    for record in (r,n):
        if not record.get('passed') or not closed(record['sources_sha256']) or not closed({str(folder/k):v for k,v in record['outputs_sha256'].items()}):raise ValueError('Current raw reference and native proof required')
    if [c['case'] for c in n['cases']]!=list(range(8)) or sum(c['solves'] for c in n['cases'])!=32:raise ValueError('All32physical inputs required')
    cases=[]
    for i in range(8):
        with np.load(folder/f'case-{i}.npz') as ref,np.load(folder/f'direction-{i}.npz') as actual:
            if actual['raw'].shape!=(len(ref['matrix']),64):raise ValueError('Complete raw device directions required')
            residuals=[]
            for matrix,gradient,expected,out,raw in zip(ref['matrix'],ref['gradient'],ref['direction'],actual['direction'],actual['raw'],strict=True):
                np.testing.assert_array_equal(raw[54:],np.r_[54.,np.zeros(9)])
                np.testing.assert_allclose(raw[:54],expected,rtol=1e-8,atol=1e-8)
                np.testing.assert_array_equal(out,raw[:54].astype(np.float32))
                a=(matrix.astype(np.float64)+matrix.T.astype(np.float64))*.5
                residual=np.linalg.norm(a@raw[:54]+gradient.astype(np.float64),np.inf)
                scale=max(1.,np.linalg.norm(a,np.inf)*np.linalg.norm(raw[:54],np.inf)+np.linalg.norm(gradient,np.inf))
                if not np.isfinite(residual) or residual/scale>=1e-12:raise ValueError('Linear backward-error bound exceeded')
                residuals.append(float(residual/scale))
            cases.append(dict(case=i,passed=True,solves=len(residuals),max_relative_backward_error=max(residuals)))
    for name in ('identity','singular','nonfinite'):
        with np.load(folder/f'direction-boundary-{name}.npz') as a:
            if name=='identity':np.testing.assert_array_equal(a['direction'],-np.ones(54,np.float32))
            elif not np.isnan(a['direction']).all() or a['raw'][54]==54:raise ValueError('Invalid input silently accepted')
    write_json(path,dict(passed=True,cases=cases,solves=32,checked_at=now(),sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'reference.json',folder/'native-direction.json')},connected_physics_verified=False,speedup_verified=False))
    print('DIRECTION_AUDIT_32_PASS')


if __name__=='__main__':audit()
