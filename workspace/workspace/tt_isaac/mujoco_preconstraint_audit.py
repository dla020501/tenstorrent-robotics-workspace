"""Independently compare native compact rows with saved original full rows."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-v1'
    path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent audit')
    r=read_json(folder/'reference.json');n=read_json(folder/'native.json')
    for record in (r,n):
        if not record.get('passed') or len(record['cases'])!=33 or not closed(record['sources_sha256']):raise ValueError('Current complete component proof required')
        if not closed({str(folder/k):v for k,v in record['outputs_sha256'].items()}):raise ValueError('Raw evidence changed')
    if not closed(r['inputs_sha256']):raise ValueError('Original full-row reference changed')
    schema=read_json(DATA/'decplm/runtime/schema.json')
    source=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    rows=[]
    for i in range(33):
        with np.load(source/f'case-{i}-constraint-inputs.npz') as a:dist=a[str(schema['names']['contact.dist'])].copy()
        # The original model uses zero includemargin; assert the underlying
        # XML/model value via independent model loading instead of assuming it.
        import mujoco
        m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
        if np.any(m.geom_margin) or np.any(m.geom_gap) or np.any(m.pair_margin) or np.any(m.pair_gap):raise ValueError('Audit requires this original zero-margin model')
        ids=np.flatnonzero(dist < np.float32(0))
        if len(ids)>64:raise ValueError('Overflow cannot receive compact credit')
        indices=np.r_[np.arange(36),36+(3*ids[:,None]+np.arange(3)).ravel()]
        with np.load(folder/f'case-{i}.npz') as c:
            assert int(c['count'])==len(ids)
            np.testing.assert_array_equal(c['mapping'][:len(ids)],ids)
        errors={}
        with np.load(source/f'case-{i}-constraint-reference.npz') as full,np.load(folder/f'native-case-{i}.npz') as actual:
            omitted=np.setdiff1d(np.arange(37521),indices)
            np.testing.assert_array_equal(full['efc_J'][omitted],0)
            np.testing.assert_array_equal(full['efc_aref'][omitted],0)
            for name,shape in [('efc_J',(228,54)),('efc_D',(228,)),('efc_aref',(228,))]:
                value=actual[name]
                if value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid native array')
                expected=np.zeros(shape,dtype=np.float32);expected[:len(indices)]=full[name][indices]
                np.testing.assert_allclose(value,expected,rtol=1e-4,atol=1e-4)
                errors[name]=float(np.max(np.abs(value-expected)))
        rows.append(dict(case=i,passed=True,contacts=len(ids),errors=errors))
    result=dict(passed=True,cases=rows,checked_at=now(),sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'reference.json',folder/'native.json',DATA/'decplm/scene-mjx.mjb')},
        relative_bound=1e-4,absolute_bound=1e-4,scope='Native selected constraints versus original full-row CPU fixtures; not a connected trajectory proof',
        full_physics_integration_verified=False,speedup_verified=False)
    write_json(path,result)
    print('INDEPENDENT_PRECONSTRAINT_AUDIT',len(rows),'PASS')


if __name__=='__main__':audit()
