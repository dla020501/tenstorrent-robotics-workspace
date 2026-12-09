"""Independent original-reference, force-balance and sticky-convergence audit."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    import mujoco
    folder=DATA/'decplm/mujoco-adaptive/batch-newton-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve batch Newton audit')
    report=dict(passed=False,batches=[],connected_physics_verified=False,speedup_verified=False)
    try:
        n=read_json(folder/'native-v2.json');r=read_json(folder/'reference.json');assert n['passed'] and n['state']=='checked' and n['trace_allocation_tracking'] and n['batch_size']==4
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        expected=[(s,[(s+i)%33 for i in range(4)]) for s in range(0,33,4)]
        assert [(b['start'],b['cases']) for b in n['batches']]==expected
        assert set(n['outputs_sha256'])=={f'native-v2-{s}.npz' for s,_ in expected}
        model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));scale=model.stat.meaninertia*54
        full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';active=DATA/'decplm/mujoco-adaptive/active-rows-v1';fr=read_json(full/'reference.json')
        frozen=0;rounds=0
        for spec in n['batches']:
            with np.load(folder/f"native-v2-{spec['start']}.npz") as a,np.load(folder/f"batch-{spec['start']}.npz") as inputs:
                done=a['done_history'];assert done.ndim==2 and done.shape[1]==4 and 1<=len(done)<=50 and np.isin(done,[0,1]).all() and done[-1].all()
                assert np.all(done[1:]>=done[:-1]);np.testing.assert_array_equal(done,a['history_3'])
                counts=np.argmax(done!=0,axis=0)+1;np.testing.assert_array_equal(a['iterations'],counts);assert counts.tolist()==spec['iterations'] and int(max(counts))==len(done)==spec['rounds'];rounds+=len(done)
                for k in range(6):
                    history=a['history_'+str(k)];assert history.shape[0]==len(done) and history.shape[1]==4 and np.isfinite(history).all();np.testing.assert_array_equal(history[-1],a[str(k)])
                    for t in range(1,len(done)):
                        for env in np.flatnonzero(done[t-1]):np.testing.assert_array_equal(history[t,env],history[t-1,env])
                frozen+=int(done[:-1].sum());errors=[];balances=[]
                for env,case in enumerate(spec['cases']):
                    inp=active/f'case-{case}-inputs.npz';ref=full/f'case-{case}-newton-reference.npz'
                    for p in (inp,ref):sources[str(p)]=digest(p)
                    with np.load(inp) as original:
                        for k in range(8):np.testing.assert_array_equal(inputs[str(k)][env],original[str(k)])
                        ids=original['ids'].copy();matrix=original['1'].astype(np.float64);smooth=original['2'].astype(np.float64);jac=original['5'].astype(np.float64)
                    force=np.zeros(37521,np.float32);rows=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()];force[rows]=a['1'][env,:len(rows)]
                    with np.load(ref) as original:
                        error=float(abs(a['0'][env]-original['0']).max());np.testing.assert_allclose(a['0'][env],original['0'],rtol=1e-4,atol=1e-2);np.testing.assert_allclose(force,original['1'],rtol=1e-4,atol=1e-2)
                    budget=fr['cases'][case]['max_c_qacc_error']
                    if budget is not None:assert (error+budget)*.005<1e-3
                    inertial=matrix@a['0'][env];reaction=jac.T@a['1'][env];norm=np.linalg.norm(inertial-smooth-reaction);balance=norm/max(1.,np.linalg.norm(inertial),np.linalg.norm(smooth),np.linalg.norm(reaction))
                    np.testing.assert_allclose(a['2'][env],reaction,rtol=1e-4,atol=1e-4)
                    assert norm/scale<model.opt.tolerance or balance<1e-4
                    errors.append(error);balances.append(float(balance))
            report['batches'].append(dict(start=spec['start'],cases=spec['cases'],passed=True,iterations=counts.tolist(),relative_force_residuals=balances,acceleration_errors=errors))
        assert frozen>0 and n['linear_replays']==n['search_replays']==rounds
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native-v2.json')})
        report.update(passed=True,sources_sha256=sources,environments=36,distinct_cases=33,linear_replays=rounds,search_replays=rounds,converged_lane_freeze_checks=frozen,original_c_budget_preserved=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_NEWTON_AUDIT_PASS',report['environments'],report['converged_lane_freeze_checks'])


if __name__=='__main__':audit()
