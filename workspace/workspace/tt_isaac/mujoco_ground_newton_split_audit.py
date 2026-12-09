"""Independent full-row and linear-equation checks for split native Newton."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/ground-newton-split-v1';path=folder/'audit.json';n=read_json(folder/'native.json',{})
    if path.exists():raise FileExistsError('Preserve split pipeline audit')
    if not n.get('passed') or [c['case'] for c in n['cases']]!=list(range(8)) or not n.get('trace_allocation_tracking') or n.get('linear_input_indices')!=[0,1,2,4,5,6,7] or not closed(n['sources_sha256']) or not closed({str(folder/k):v for k,v in n['outputs_sha256'].items()}):raise ValueError('Complete tracked native evidence required')
    if n.get('linear_replays')!=n.get('search_replays') or n.get('linear_replays')!=sum(c['iterations'] for c in n['cases']):raise ValueError('All iterations must use actual trace replay')
    source=DATA/'decplm/mujoco-adaptive/nativeccd-ground-tiled-v1';reference=read_json(source/'reference.json');cases=[]
    if not closed(reference['sources_sha256']) or not closed({str(source/k):v for k,v in reference['fixtures_sha256'].items()}):raise ValueError('Original full reference changed')
    for i,spec in enumerate(reference['cases']):
        with np.load(folder/f'native-{i}.npz') as actual,np.load(source/f'case-{i}-newton-reference.npz') as expected:
            if not all(np.isfinite(actual[k]).all() for k in actual.files) or int(actual['3'])!=1:raise ValueError('Nonfinite or unfinished solve')
            np.testing.assert_allclose(actual['0'],expected['0'],rtol=1e-4,atol=1e-2)
            np.testing.assert_allclose(actual['ground_force'],expected['1'],rtol=1e-4,atol=1e-2)
            np.testing.assert_allclose(actual['2'],expected['2'],rtol=1e-4,atol=1e-2)
            error=float(abs(actual['0']-expected['0']).max())
            if spec['max_c_qacc_error'] is not None and (error+spec['max_c_qacc_error'])*.005>=1e-3:raise ValueError('Conservative C velocity budget exceeded')
            raw=actual['raw_direction'];np.testing.assert_array_equal(raw[54:],np.r_[54.,np.zeros(9)])
            np.testing.assert_array_equal(actual['direction'],raw[:54].astype(np.float32))
            a=(actual['matrix'].astype(np.float64)+actual['matrix'].T.astype(np.float64))*.5
            g=actual['gradient'].astype(np.float64)
            residual=np.linalg.norm(a@raw[:54]+g,np.inf)/max(1.,np.linalg.norm(a,np.inf)*np.linalg.norm(raw[:54],np.inf)+np.linalg.norm(g,np.inf))
            if residual>=1e-12:raise ValueError('Direction residual bound exceeded')
            cases.append(dict(case=i,passed=True,acceleration_error=error,relative_backward_error=float(residual)))
    write_json(path,dict(passed=True,cases=cases,checked_at=now(),sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'native.json',source/'reference.json')},connected_physics_verified=False,speedup_verified=False))
    print('GROUND_SPLIT_NEWTON_NATIVE_AUDIT_8_PASS')


if __name__=='__main__':audit()
