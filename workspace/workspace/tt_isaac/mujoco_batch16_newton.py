"""Original Newton equations with independent, sticky per-environment convergence."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def programs(model):
    import jax
    import jax.numpy as jp
    from .mujoco_newton_split import programs as single_programs
    linear,search=single_programs(model)
    linear=jax.vmap(linear);search=jax.vmap(search)
    def advance(direction,acceleration,mass,smooth,free,friction,jac,weight,target,previous_force,previous_reaction,done,previous_cost,previous_norm):
        output=search(direction,acceleration,mass,smooth,free,friction,jac,weight,target)
        previous=(acceleration,previous_force,previous_reaction,done,previous_cost,previous_norm)
        return tuple(jp.where(done.reshape((done.shape[0],)+(1,)*(value.ndim-1))!=0,old,value) for old,value in zip(previous,output,strict=True))
    return linear,advance


def prepare():
    import jax,mujoco
    from mujoco import mjx
    folder=DATA/'decplm/mujoco-adaptive/batch16-newton-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve batch Newton reference attempt')
    source=DATA/'decplm/mujoco-adaptive/active-rows-v1';full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';single=DATA/'decplm/mujoco-adaptive/newton-split-v1'
    reference=read_json(single/'reference.json');assert reference['passed'] and closed(reference['sources_sha256'])
    sources={**reference['sources_sha256'],**{str(single/k):v for k,v in reference['outputs_sha256'].items()}};assert closed(sources)
    for p in (Path(__file__),source/'reference.json',full/'reference.json',single/'reference.json',DATA/'decplm/scene-mjx.mjb'):sources[str(p)]=digest(p)
    report=dict(passed=False,batches=[],batch_size=16,sources_sha256=sources,native_verified=False,connected_physics_verified=False,speedup_verified=False)
    try:
        model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
        linear,search=programs(model);linear=jax.jit(linear,backend='cpu');search=jax.jit(search,backend='cpu')
        full_reference=read_json(full/'reference.json')
        for start in range(0,33,16):
            cases=[(start+i)%33 for i in range(16)];inputs=[];ids=[]
            for case in cases:
                p=source/f'case-{case}-inputs.npz';sources[str(p)]=digest(p)
                with np.load(p) as a:inputs.append([a[str(k)].copy() for k in range(8)]);ids.append(a['ids'].copy())
            values=[np.stack([v[k] for v in inputs]) for k in range(8)];initial=[v.copy() for v in values]
            previous=[values[0].copy(),np.zeros((16,228),np.float32),np.zeros((16,54),np.float32),np.zeros(16,np.uint32),np.zeros(16,np.float32),np.zeros(16,np.float32)]
            history=[];counts=np.zeros(16,np.int32);frozen_verified=0
            for iteration in range(50):
                matrix,gradient=[np.asarray(x) for x in linear(*values)];direction=np.zeros((16,54),np.float32)
                old_done=previous[3].copy()
                for env in range(16):
                    if old_done[env]:continue
                    symmetric=(matrix[env].astype(np.float64)+matrix[env].T.astype(np.float64))*.5
                    factor=np.linalg.cholesky(symmetric);direction[env]=-np.linalg.solve(factor.T,np.linalg.solve(factor,gradient[env].astype(np.float64)))
                result=[np.asarray(x) for x in search(direction,*values,*previous[1:])]
                for env in range(16):
                    if old_done[env]:
                        for old,new in zip(previous,result,strict=True):np.testing.assert_array_equal(old[env],new[env])
                        frozen_verified+=1
                    else:counts[env]+=1
                previous=result;values[0]=result[0];history.append(result[3].copy())
                if result[3].all():break
            else:raise ValueError('Original 50-iteration limit exceeded')
            errors=[]
            for env,case in enumerate(cases):
                rows=np.r_[np.arange(36),36+(ids[env][:,None]*3+np.arange(3)).ravel()];expanded=np.zeros(37521,np.float32);expanded[rows]=result[1][env,:len(rows)]
                p=full/f'case-{case}-newton-reference.npz';sources[str(p)]=digest(p)
                with np.load(p) as expected:
                    error=float(abs(result[0][env]-expected['0']).max())
                    np.testing.assert_allclose(result[0][env],expected['0'],rtol=1e-4,atol=1e-2)
                    np.testing.assert_allclose(expanded,expected['1'],rtol=1e-4,atol=1e-2)
                budget=full_reference['cases'][case]['max_c_qacc_error']
                if budget is not None and (error+budget)*.005>=1e-3:raise ValueError(f'Case {case} original conservative C velocity budget exceeded')
                errors.append(error)
            np.savez_compressed(folder/f'batch-{start}.npz',**{str(k):v for k,v in enumerate(initial)},**{'output_'+str(k):v for k,v in enumerate(result)},done_history=np.asarray(history),iterations=counts)
            report['batches'].append(dict(start=start,cases=cases,passed=True,iterations=counts.tolist(),rounds=iteration+1,frozen_environments_checked=frozen_verified,acceleration_errors=errors));print('BATCH_NEWTON_CPU',start,counts.tolist(),flush=True)
        assert sum(b['frozen_environments_checked'] for b in report['batches'])>0
        report.update(passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('batch-*.npz')})
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
