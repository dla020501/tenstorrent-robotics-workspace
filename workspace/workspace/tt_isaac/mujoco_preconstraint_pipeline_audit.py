"""Independent audit of actual selector maps, fallback flags and constraint rows."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

BOUNDARIES={'capacity-0','capacity-64','capacity-65','subnormal-signed-zero','nan','inf','negative-inf'}


def check_selection(dist,mapping,count,flag):
    if dist.shape!=(12495,) or dist.dtype!=np.float32 or mapping.shape!=(64,) or mapping.dtype!=np.int32:
        raise ValueError('Invalid selector shapes or types')
    ids=np.flatnonzero(np.isfinite(dist)&(dist<0))
    fallback=not np.isfinite(dist).all() or len(ids)>64
    if int(count)!=len(ids) or int(flag)!=int(fallback):raise ValueError('Wrong count or fallback')
    expected=np.zeros(64,np.int32);expected[:min(64,len(ids))]=ids[:64]
    np.testing.assert_array_equal(mapping,expected)
    return ids,fallback


def audit():
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-pipeline-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent audit')
    report=read_json(folder/'native.json')
    expected={f'case-{i}.npz' for i in range(33)}|{f'boundary-{n}.npz' for n in BOUNDARIES}
    if not report.get('passed') or not closed(report['sources_sha256']) or set(report['outputs_sha256'])!=expected or not closed({str(folder/k):v for k,v in report['outputs_sha256'].items()}):raise ValueError('Current full raw device evidence required')
    if not report.get('trace_allocation_tracking') or report.get('trace_replays')!=33:raise ValueError('Tracked33replays required')
    base=DATA/'decplm/mujoco-adaptive/preconstraint-v1'
    r=read_json(base/'reference.json')
    if not closed(r['sources_sha256']) or not closed(r['inputs_sha256']):raise ValueError('Original reference changed')
    schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';cases=[]
    for i in range(33):
        with np.load(folder/f'case-{i}.npz') as a,np.load(full/f'case-{i}-constraint-inputs.npz') as inputs,np.load(full/f'case-{i}-constraint-reference.npz') as oracle:
            dist=inputs[str(schema['names']['contact.dist'])]
            np.testing.assert_array_equal(a['dist'],dist)
            ids,fallback=check_selection(dist,a['mapping'],a['count'],a['flag'])
            if fallback:raise ValueError('Compact constraints cannot be credited on fallback')
            indices=np.r_[np.arange(36),36+(3*ids[:,None]+np.arange(3)).ravel()]
            omitted=np.setdiff1d(np.arange(37521),indices)
            for name in ('efc_J','efc_aref'):np.testing.assert_array_equal(oracle[name][omitted],0)
            errors={}
            for name,shape in [('efc_J',(228,54)),('efc_D',(228,)),('efc_aref',(228,))]:
                value=a[name]
                if value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid actual output')
                expected_value=np.zeros(shape,np.float32);expected_value[:len(indices)]=oracle[name][indices]
                np.testing.assert_allclose(value,expected_value,rtol=1e-4,atol=1e-4)
                errors[name]=float(abs(value-expected_value).max())
            with np.load(full/f'case-{i}-newton-reference.npz') as newton:
                np.testing.assert_allclose(a['acceleration'],newton['0'],rtol=1e-4,atol=1e-2)
                np.testing.assert_allclose(a['force'],newton['1'],rtol=1e-4,atol=1e-2)
                error=float(abs(a['acceleration']-newton['0']).max())
            spec=read_json(full/'reference.json')['cases'][i]
            if spec['max_c_qacc_error'] is not None and (error+spec['max_c_qacc_error'])*.005>=1e-3:raise ValueError('Conservative original C velocity budget exceeded')
            with np.load(full/f'case-{i}-newton-inputs.npz') as newton:
                np.testing.assert_array_equal(a['friction'][:len(ids)],newton['4'][ids])
            cases.append(dict(case=i,passed=True,errors=errors,acceleration_error=error))
    for name in BOUNDARIES:
        with np.load(folder/f'boundary-{name}.npz') as a:check_selection(a['dist'],a['mapping'],a['count'],a['flag'])
    result=dict(passed=True,cases=cases,boundary_cases=sorted(BOUNDARIES),device_selection_verified=True,
        full_physics_integration_verified=False,speedup_verified=False,checked_at=now(),
        sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'native.json',base/'reference.json')})
    write_json(path,result);print('SELECTED_AUDIT',len(cases),len(BOUNDARIES),'PASS')


if __name__=='__main__':audit()
