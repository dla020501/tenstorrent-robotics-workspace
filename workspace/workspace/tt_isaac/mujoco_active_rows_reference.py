"""Lossless storage candidate for zero-Jacobian, zero-target contact triples.

All 36 joint-limit rows remain. A contact is omitted only if all three
Jacobian rows AND all three targets are exactly zero. Its cone force/cost
then vanish for every acceleration, even though its impedance is nonzero.
Overflow must use the complete existing NPU solve, never truncate contacts.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

CAPACITY=64
LIMITS=36
CONTACTS=12495
ROWS=LIMITS+3*CAPACITY
FULL_ROWS=37521


def directory():return DATA/'decplm/mujoco-adaptive/active-rows-v1'


def contact_indices(jac,target):
    if jac.shape!=(FULL_ROWS,54) or target.shape!=(FULL_ROWS,):raise ValueError('Complete original constraint arrays required')
    return np.flatnonzero(np.any(jac[LIMITS:].reshape(CONTACTS,3,54)!=0,axis=(1,2))
        |np.any(target[LIMITS:].reshape(CONTACTS,3)!=0,axis=1)).astype('int32')


def pack(values):
    if len(values)!=8 or not all(np.isfinite(x).all() for x in values):raise ValueError('All finite original Newton inputs required')
    acceleration,mass,smooth,free,friction,jac,weight,target=values
    if friction.shape!=(CONTACTS,5) or weight.shape!=(FULL_ROWS,):raise ValueError('Original full material/weight arrays required')
    ids=contact_indices(jac,target)
    if len(ids)>CAPACITY:return None,ids
    rows=np.r_[np.arange(LIMITS),LIMITS+(ids[:,None]*3+np.arange(3)).ravel()].astype('int32')
    pj=np.zeros((ROWS,54),dtype='float32');pd=np.zeros(ROWS,dtype='float32');pt=np.zeros(ROWS,dtype='float32')
    pf=np.ones((CAPACITY,5),dtype='float32')
    pj[:len(rows)]=jac[rows];pd[:len(rows)]=weight[rows];pt[:len(rows)]=target[rows];pf[:len(ids)]=friction[ids]
    omitted=np.setdiff1d(np.arange(FULL_ROWS),rows)
    np.testing.assert_array_equal(jac[omitted],0.);np.testing.assert_array_equal(target[omitted],0.)
    return [acceleration,mass,smooth,free,pf,pj,pd,pt],ids


def expand(force,ids):
    if force.shape!=(ROWS,) or len(ids)>CAPACITY:raise ValueError('Valid compact force/map required')
    result=np.zeros(FULL_ROWS,dtype=force.dtype);result[:LIMITS]=force[:LIMITS]
    rows=LIMITS+(ids[:,None]*3+np.arange(3)).ravel()
    result[rows]=force[LIMITS:LIMITS+len(ids)*3]
    return result


def program(model):
    from .jax_newton import iteration
    def compute(acceleration,mass,smooth,free,friction,jac,weight,target):
        state=SimpleNamespace(ne=0,nf=0,nl=LIMITS,ncon=CAPACITY,nefc=ROWS,
            qM=mass,qfrc_smooth=smooth,qacc_smooth=free,efc_J=jac,efc_D=weight,efc_aref=target,
            contact=SimpleNamespace(dim=np.full(CAPACITY,3),efc_address=np.arange(CAPACITY)*3+LIMITS,friction=friction))
        return iteration(model,state,acceleration)
    return compute


def sources():
    paths=[Path(__file__),ROOT/'tt_isaac/jax_newton.py',ROOT/'tt_isaac/jax_contact_solver.py',
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/mujoco-adaptive/allrows-solver-v2/reference.json',
        DATA/'decplm/mujoco-adaptive/allrows-solver-v2/contract.json',
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    return {str(p):digest(p) for p in paths}


def prepare():
    import jax
    import mujoco
    from mujoco import mjx
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve active-row CPU proof')
    full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';r=read_json(full/'reference.json')
    if not r.get('passed') or not closed(r['sources_sha256']) or len(r['cases'])!=33:raise ValueError('Complete original solver reference required')
    model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
    function=jax.jit(program(model),backend='cpu');cases=[];inputs={}
    for spec in r['cases']:
        index=spec['case'];file=full/f'case-{index}-newton-inputs.npz';oracle=full/f'case-{index}-newton-reference.npz'
        inputs[str(file)]=digest(file);inputs[str(oracle)]=digest(oracle)
        with np.load(file) as a:values=[a[str(i)].copy() for i in range(8)]
        packed,ids=pack(values)
        if packed is None:raise ValueError('Reference contact count exceeds candidate capacity')
        np.savez(folder/f'case-{index}-inputs.npz',**{str(i):x for i,x in enumerate(packed)},ids=ids)
        for count in range(50):
            result=function(*packed);packed[0]=result[0]
            if int(result[3]):break
        else:raise ValueError('Unchanged Newton failed within original50iterations')
        actual=[np.asarray(x) for x in result];expanded=expand(actual[1],ids)
        with np.load(oracle) as a:
            acceleration_error=float(abs(actual[0]-a['0']).max());force_error=float(abs(expanded-a['1']).max())
            np.testing.assert_allclose(actual[0],a['0'],rtol=1e-4,atol=1e-2)
            np.testing.assert_allclose(expanded,a['1'],rtol=1e-4,atol=1e-2)
        if spec['max_c_qacc_error'] is not None and (acceleration_error+spec['max_c_qacc_error'])*.005>=1e-3:
            raise AssertionError('Conservative original C velocity-error budget failed')
        np.savez(folder/f'case-{index}-reference.npz',**{str(i):x for i,x in enumerate(actual)},expanded=expanded)
        sentinel=np.arange(ROWS,dtype='float32')+1;expanded_sentinel=expand(sentinel,ids)
        mapping=np.r_[np.arange(LIMITS),LIMITS+(ids[:,None]*3+np.arange(3)).ravel()]
        np.testing.assert_array_equal(expanded_sentinel[mapping],sentinel[:len(mapping)])
        cases.append(dict(case=index,passed=True,kind=spec['kind'],contacts=len(ids),rows=LIMITS+len(ids)*3,
            acceleration_error=acceleration_error,force_error=force_error,iterations=count+1))
        print('ACTIVE_ROWS_CPU',index,len(ids),acceleration_error,force_error,flush=True)
    # An explicit storage witness checks the overflow contract, not dynamics.
    with np.load(full/'case-0-newton-inputs.npz') as a:values=[a[str(i)].copy() for i in range(8)]
    values[5]=np.zeros_like(values[5]);values[7]=np.zeros_like(values[7]);values[5][LIMITS+np.arange(CAPACITY+1)*3,0]=1.
    overflow,ids=pack(values)
    if overflow is not None or len(ids)!=CAPACITY+1:raise AssertionError('Overflow must reject compact execution')
    report=dict(passed=True,cases=cases,capacity=CAPACITY,compact_rows=ROWS,original_rows=FULL_ROWS,
        original_contacts=CONTACTS,limit_rows=LIMITS,omission_rule='All three J rows and targets exactly zero; D alone does not select contacts',
        overflow_requires_full_npu=True,overflow_witness_contacts=len(ids),sources_sha256=sources(),inputs_sha256=inputs,
        outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')},native_verified=False,
        connected_physics_verified=False,speedup_verified=False,task_success=False,checked_at=now())
    write_json(folder/'reference.json',report);return report


def checked():
    c=read_json(directory()/'reference.json',{})
    if (not c.get('passed') or len(c.get('cases',[]))!=33 or c.get('sources_sha256')!=sources()
        or not c.get('overflow_requires_full_npu') or not closed(c.get('inputs_sha256'))
        or not closed({str(directory()/k):v for k,v in c.get('outputs_sha256',{}).items()})):
        raise ValueError('Current complete zero-row mathematical proof required')
    return c


if __name__=='__main__':prepare()
