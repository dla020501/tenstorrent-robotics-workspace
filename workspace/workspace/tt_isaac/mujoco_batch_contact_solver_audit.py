"""Independent audit of live batched contact-to-solver and device force restoration."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    import mujoco
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-contact-solver-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve live batch pipeline audit')
    report=dict(passed=False,batches=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    try:
        n=read_json(folder/'native-v2.json');assert n['passed'] and n['state']=='checked' and n['trace_allocation_tracking'] and n['batch_size']==4 and n['constraint_replays']==9
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        expected=[(s,[(s+i)%33 for i in range(4)]) for s in range(0,33,4)]
        assert [(b['start'],b['cases']) for b in n['batches']]==expected
        assert set(n['outputs_sha256'])=={f'batch-v2-{s}.npz' for s,_ in expected}
        full=root/'allrows-solver-v2';ref=read_json(full/'reference.json');schema=read_json(DATA/'decplm/runtime/schema.json');model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
        with np.load(root/'preconstraint-gather-v1/metadata.npz') as m:margin=m['includemargin'].copy();friction=m['friction'].copy()
        rounds=0
        for spec in n['batches']:
            errors=[]
            with np.load(folder/f"batch-v2-{spec['start']}.npz") as a:
                assert a['expanded_force'].shape==(4,37521);assert a['0'].shape==(4,54)
                np.testing.assert_array_equal(a['iterations'],spec['iterations']);assert ((a['iterations']>=1)&(a['iterations']<=50)).all();rounds+=int(a['iterations'].max())
                np.testing.assert_array_equal(a['3'],np.ones(4,np.uint32))
                for env,case in enumerate(spec['cases']):
                    inputs=full/f'case-{case}-constraint-inputs.npz';constraint_ref=full/f'case-{case}-constraint-reference.npz';newton_ref=full/f'case-{case}-newton-reference.npz';newton_inputs=full/f'case-{case}-newton-inputs.npz'
                    for p in (inputs,constraint_ref,newton_ref,newton_inputs):sources[str(p)]=digest(p)
                    with np.load(inputs) as i:ids=np.flatnonzero(i[str(schema['names']['contact.dist'])]<margin)
                    assert len(ids)<=64;mapping=np.pad(ids,(0,64-len(ids)))
                    np.testing.assert_array_equal(a['mapping'][env],mapping)
                    for key in ('status','contact_status'):np.testing.assert_array_equal(a[key][env],[0,len(ids),0,0,0,0,0,0])
                    np.testing.assert_array_equal(a['friction'][env,:len(ids)],friction[ids]);np.testing.assert_array_equal(a['friction'][env,len(ids):],1.)
                    rows=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
                    with np.load(constraint_ref) as c:
                        for k in ('efc_J','efc_D','efc_aref'):
                            expected_rows=np.zeros_like(a[k][env]);expected_rows[:len(rows)]=c[k][rows]
                            np.testing.assert_allclose(a[k][env],expected_rows,rtol=1e-4,atol=1e-4)
                            np.testing.assert_array_equal(a[k][env,len(rows):],0.)
                    restored=np.zeros(37521,np.float32);restored[rows]=a['1'][env,:len(rows)]
                    np.testing.assert_array_equal(a['expanded_force'][env],restored)
                    with np.load(newton_ref) as c:
                        error=float(abs(a['0'][env]-c['0']).max());np.testing.assert_allclose(a['0'][env],c['0'],rtol=1e-4,atol=1e-2);np.testing.assert_allclose(a['expanded_force'][env],c['1'],rtol=1e-4,atol=1e-2)
                    budget=ref['cases'][case]['max_c_qacc_error']
                    if budget is not None:assert (error+budget)*.005<1e-3
                    with np.load(newton_inputs) as i:mass=i['1'].astype(np.float64);smooth=i['2'].astype(np.float64)
                    reaction=a['efc_J'][env].astype(np.float64).T@a['1'][env];inertial=mass@a['0'][env]
                    np.testing.assert_allclose(a['2'][env],reaction,rtol=1e-4,atol=1e-4)
                    residual=np.linalg.norm(inertial-smooth-reaction);relative=residual/max(1.,np.linalg.norm(inertial),np.linalg.norm(smooth),np.linalg.norm(reaction))
                    assert residual/(model.stat.meaninertia*54)<model.opt.tolerance or relative<1e-4
                    errors.append(error)
            report['batches'].append(dict(start=spec['start'],cases=spec['cases'],passed=True,acceleration_errors=errors))
        assert n['linear_replays']==n['search_replays']==rounds
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native-v2.json')})
        report.update(passed=True,sources_sha256=sources,environments=36,distinct_cases=33,constraint_replays=9,newton_replays=rounds,device_full_force_restoration_verified=True,original_c_budget_preserved=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_CONTACT_SOLVER_AUDIT_PASS',report['environments'],report['newton_replays'])


if __name__=='__main__':audit()
