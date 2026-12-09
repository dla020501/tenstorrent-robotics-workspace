"""Independent C replay of every actual batched analytic sphere contact."""
import numpy as np
from .storage import read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_sphere_reference import directory,original_oracle,evaluate
from .mujoco_batch_sphere_native import checked


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();path=folder/'audit.json';ref=checked();n=read_json(folder/'native.json')
    if path.exists():raise FileExistsError('Preserve independent sphere audit')
    schedule=[(b,f,s,[(s+e)%442 for e in range(b)]) for b in (4,16) for f in ('plane','box') for s in range(0,442,b)]
    if not n.get('passed') or not closed(n['sources_sha256']) or [(r['batch_size'],r['family'],r['start'],r['cases']) for r in n['records']]!=schedule:raise ValueError('All physical batched inputs required')
    report=dict(state='running',passed=False,sources_sha256={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)},records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);total=contacts=boundary=0;oracles={f:original_oracle(f) for f in ('plane','box')}
    try:
        for row in n['records']:
            p=folder/row['file'];family=row['family'];cases=[c for c in ref['cases'] if c['family']==family]
            if not row['passed'] or digest(p)!=row['output_sha256']:raise ValueError('Actual contacts changed')
            report['sources_sha256'][str(p)]=digest(p)
            with np.load(p) as a:actual={k:a[k].copy() for k in a.files}
            with np.load(folder/(family+'-metadata.npz')) as a:metadata=a['metadata'].copy()
            produced=0;errors={k:0. for k in ('dist','pos','frame')}
            for e,i in enumerate(row['cases']):
                source=folder/cases[i]['file'];report['sources_sha256'][str(source)]=digest(source)
                with np.load(source) as a:
                    np.testing.assert_array_equal(actual['position'][e],a['position']);np.testing.assert_array_equal(actual['rotation'][e],a['rotation'])
                wanted=evaluate(*oracles[family],metadata,actual['position'][e],actual['rotation'][e])
                for k in ('dist','pos','frame'):
                    np.testing.assert_allclose(actual[k][e],wanted[k],rtol=1e-6,atol=2e-7);errors[k]=max(errors[k],float(abs(actual[k][e]-wanted[k]).max()))
                np.testing.assert_array_equal(actual['counts'][e,:,0],wanted['counts']);np.testing.assert_array_equal(actual['counts'][e,:,1:],0)
                produced+=int(wanted['counts'].sum());boundary+=int(cases[i]['kind']=='boundary')
            total+=row['batch_size']*len(metadata);contacts+=produced;report['records'].append(dict(**row,independent_original_c_verified=True,pair_cases=row['batch_size']*len(metadata),contacts=produced,errors=errors))
        report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in n['records']),groups=['g5','g19'],batch_sizes=[4,16],pair_cases=total,contacts=contacts,boundary_environments=boundary,independent_original_c_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_SPHERE_AUDIT_PASS',report['environments'],total,contacts,boundary,flush=True)
    return report

if __name__=='__main__':audit()
