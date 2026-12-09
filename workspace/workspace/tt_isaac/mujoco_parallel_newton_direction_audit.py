"""Independent equation residual and isolation audit for parallel Newton solves."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/parallel-newton-direction-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve batched direction audit')
    n=read_json(folder/'native.json');report=dict(passed=False,batches=[],boundaries=[],connected_physics_verified=False,speedup_verified=False)
    try:
        assert n['passed'] and n['state']=='checked' and n['recovery_verified']
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        original=DATA/'decplm/mujoco-adaptive/newton-split-v1';fixtures=[]
        for spec in read_json(original/'reference.json')['cases']:
            with np.load(original/f"case-{spec['case']}.npz") as a:
                for j in range(len(a['matrix'])):fixtures.append((spec['case'],j,a['matrix'][j].copy(),a['gradient'][j].copy()))
        assert len(fixtures)==160
        expected_batches=[];files=set()
        def check(name,matrix,gradient,invalid=None):
            files.add(name+'.npz');worst=0.
            with np.load(folder/(name+'.npz')) as a:
                np.testing.assert_array_equal(a['matrix'],matrix);np.testing.assert_array_equal(a['gradient'],gradient)
                assert a['actual'].shape==(len(matrix),54) and a['raw'].shape==(len(matrix),64)
                for env,(m,g) in enumerate(zip(matrix,gradient,strict=True)):
                    raw=a['raw'][env];out=a['actual'][env]
                    if env==invalid:assert raw[54]!=54 and np.isnan(out).all() and np.isnan(raw[:54]).all();continue
                    np.testing.assert_array_equal(raw[54:],np.r_[54.,np.zeros(9)]);np.testing.assert_array_equal(out,raw[:54].astype(np.float32))
                    symmetric=(m.astype(np.float64)+m.T.astype(np.float64))*.5
                    expected=np.linalg.solve(symmetric,-g.astype(np.float64));np.testing.assert_allclose(raw[:54],expected,rtol=1e-8,atol=1e-8)
                    residual=np.linalg.norm(symmetric@raw[:54]+g,np.inf);scale=max(1.,np.linalg.norm(symmetric,np.inf)*np.linalg.norm(raw[:54],np.inf)+np.linalg.norm(g,np.inf))
                    assert np.isfinite(residual) and residual/scale<1e-12;worst=max(worst,float(residual/scale))
            return worst
        for b in (4,16):
            for start in range(0,160,b):
                f=fixtures[start:start+b];identities=[[x[0],x[1]] for x in f];expected_batches.append((b,start,identities))
                worst=check(f'batch-{b}-{start}',np.stack([x[2] for x in f]),np.stack([x[3] for x in f]))
                report['batches'].append(dict(batch_size=b,start=start,passed=True,max_relative_backward_error=worst))
            matrix=np.stack([x[2] for x in fixtures[:b]]);gradient=np.stack([x[3] for x in fixtures[:b]])
            for name in ('singular','nan-matrix','inf-gradient'):
                m=matrix.copy();g=gradient.copy()
                if name=='singular':m[1]=0
                elif name=='nan-matrix':m[1,2,3]=np.nan
                else:g[1,4]=np.inf
                check(f'boundary-{b}-{name}',m,g,1);report['boundaries'].append(dict(batch_size=b,name=name,passed=True))
            check(f'recovery-{b}',matrix,gradient)
        assert [(r['batch_size'],r['start'],r['identities']) for r in n['batches']]==expected_batches
        assert [(r['batch_size'],r['name']) for r in n['boundaries']]==[(b,name) for b in (4,16) for name in ('singular','nan-matrix','inf-gradient')]
        assert set(n['outputs_sha256'])==files
        baseline=folder.parent/'batch-newton-direction-v1';old=read_json(baseline/'audit.json')
        assert old['passed'] and closed(old['sources_sha256']);sources.update(old['sources_sha256']);sources[str(baseline/'audit.json')]=digest(baseline/'audit.json')
        for name in files:
            with np.load(folder/name) as a,np.load(baseline/name) as b:
                assert set(a.files)==set(b.files)
                for key in a.files:assert a[key].shape==b[key].shape and a[key].dtype==b[key].dtype and a[key].tobytes()==b[key].tobytes(),(name,key)
        report['bit_exact_previous']=True
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native.json')})
        report.update(passed=True,sources_sha256=sources,batch_sizes=[4,16],original_systems=160,physical_solves=320,failure_isolation_verified=True,recovery_verified=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_DIRECTION_AUDIT_PASS',report['physical_solves'])


if __name__=='__main__':audit()
