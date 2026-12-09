"""Independent original-input and environment-isolation audit for batched contacts."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_preconstraint_gather import FIELDS


def audit():
    folder=DATA/'decplm/mujoco-adaptive/batch-contacts-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve batched contact audit')
    n=read_json(folder/'native.json');report=dict(passed=False,files=[],connected_physics_verified=False,speedup_verified=False)
    try:
        assert n['passed'] and n['state']=='checked' and n['recovery_verified']
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
        with np.load(DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1/metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
        fixtures=[]
        for i in range(33):
            with np.load(full/f'case-{i}-constraint-inputs.npz') as a:fixtures.append([a[str(schema['names']['contact.'+k])].copy() for k in FIELDS[:3]])
        expected_files={};expected_batches=[];expected_boundaries=[]
        for b in (4,16):
            for start in range(0,33,b):
                ids=[(start+e)%33 for e in range(b)];name=f'batch-{b}-{start}.npz'
                expected_files[name]=[np.stack([fixtures[i][k] for i in ids]) for k in range(3)];expected_batches.append((b,ids,name))
            for mode in ('mixed-capacity','nonfinite-dist','nonfinite-pos','nonfinite-frame'):
                values=[np.stack([fixtures[e%33][k] for e in range(b)]) for k in range(3)]
                if mode=='mixed-capacity':
                    for e,count in enumerate((0,64,65,1)):values[0][e]=1.;values[0][e,:count]=-1.
                elif mode=='nonfinite-dist':values[0][1,42]=np.nan
                else:values[0][1,42]=-1.;values[FIELDS.index(mode.removeprefix('nonfinite-'))][1,42]=np.nan
                name=f'boundary-{b}-{mode}.npz';expected_files[name]=values;expected_boundaries.append((b,mode,name))
            expected_files[f'recovery-{b}.npz']=[np.stack([fixtures[(e+5)%33][k] for e in range(b)]) for k in range(3)]
        assert [(r['batch_size'],r['cases'],r['file']) for r in n['batches']]==expected_batches
        assert [(r['batch_size'],r['name'],r['file']) for r in n['boundaries']]==expected_boundaries
        assert set(n['outputs_sha256'])==set(expected_files)
        environments=0
        for filename,values in expected_files.items():
            with np.load(folder/filename) as a:
                for k,v in zip(FIELDS[:3],values,strict=True):np.testing.assert_array_equal(a['input_'+k],v)
                b=len(values[0]);environments+=b
                for env in range(b):
                    dist=values[0][env];ids=np.flatnonzero(np.isfinite(dist)&(dist<0));bad=not np.isfinite(dist).all() or len(ids)>64
                    mapping=np.pad(ids[:64],(0,64-min(64,len(ids))))
                    np.testing.assert_array_equal(a['mapping'][env],mapping);assert a['count'][env]==len(ids)
                    np.testing.assert_array_equal(a['selection_status'][env],[int(bad),len(ids),int(not np.isfinite(dist).all()),0,0,0,0,0])
                    if not bad:bad=any(not np.isfinite(values[k][env][ids]).all() for k in (1,2))
                    np.testing.assert_array_equal(a['status'][env],[int(bad),len(ids),0,0,0,0,0,0])
                    if bad:assert np.isnan(a['dist'][env]).any()
                    else:
                        for k in FIELDS:
                            expected=(values[FIELDS.index(k)][env] if k in FIELDS[:3] else metadata[k])[mapping]
                            np.testing.assert_array_equal(a[k][env],expected)
            report['files'].append(dict(file=filename,passed=True,environments=b))
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native.json')})
        report.update(passed=True,sources_sha256=sources,environments=environments,batch_sizes=[4,16],independent_environment_isolation_verified=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_CONTACTS_AUDIT_PASS',len(report['files']),report['environments'])


if __name__=='__main__':audit()
