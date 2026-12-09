"""Audit each batched device environment against the original full constraint rows."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/batch-constraints-v2';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent batched constraint audit')
    report=dict(passed=False,batches=[],connected_physics_verified=False,speedup_verified=False)
    try:
        n=read_json(folder/'native.json');r=read_json(folder/'reference.json')
        assert n['passed'] and n['state']=='checked' and n['batch_size']==4 and n['trace_replays']==9 and n['trace_allocation_tracking']
        assert [(b['start'],b['cases']) for b in n['batches']]==[(s,[(s+e)%33 for e in range(4)]) for s in range(0,33,4)]
        assert set(n['outputs_sha256'])=={f'native-{s}.npz' for s in range(0,33,4)}
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
        with np.load(DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1/metadata.npz') as a:margin=a['includemargin'].copy()
        for spec in n['batches']:
            errors={k:0. for k in ('efc_J','efc_D','efc_aref')}
            with np.load(folder/f"native-{spec['start']}.npz") as a:
                for env,case in enumerate(spec['cases']):
                    inp=full/f'case-{case}-constraint-inputs.npz';ref=full/f'case-{case}-constraint-reference.npz'
                    for p in (inp,ref):sources[str(p)]=digest(p)
                    with np.load(inp) as i:ids=np.flatnonzero(i[str(schema['names']['contact.dist'])]<margin)
                    assert len(ids)<=64
                    np.testing.assert_array_equal(a['mapping'][env],np.pad(ids,(0,64-len(ids))))
                    for k in ('status','selection_status'):np.testing.assert_array_equal(a[k][env],[0,len(ids),0,0,0,0,0,0])
                    rows=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
                    with np.load(ref) as refdata:
                        for k in errors:
                            actual=a[k][env];expected=np.zeros_like(actual);expected[:len(rows)]=refdata[k][rows]
                            np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4)
                            np.testing.assert_array_equal(actual[len(rows):],0.)
                            errors[k]=max(errors[k],float(abs(actual-expected).max()))
            report['batches'].append(dict(start=spec['start'],cases=spec['cases'],passed=True,errors=errors))
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native.json')})
        report.update(passed=True,batch_size=4,environments=36,distinct_cases=33,trace_replays=9,sources_sha256=sources,original_full_constraint_rows_verified=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_CONSTRAINT_AUDIT_PASS',report['environments'])


if __name__=='__main__':audit()
