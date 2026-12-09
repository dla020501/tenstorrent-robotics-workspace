"""Independent mixed-path routing, original output and unaffected-lane audit."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

SPECS=(('normal',[0,0,0,0],None),('forced-one',[0,1,0,0],None),('forced-two',[1,0,0,1],None),('forced-all',[1,1,1,1],None),('overflow-65',[0,1,0,0],(1,65)),('overflow-80',[0,0,1,0],(2,80)))


def audit():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-fallback-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve mixed fallback independent audit')
    report=dict(passed=False,scenarios=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    try:
        n=read_json(folder/'native-v3.json');assert n['passed'] and n['state']=='checked' and n['physics_cpu_fallback'] is False
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        assert [v['name'] for v in n['scenarios']]==[s[0] for s in SPECS]
        assert set(n['outputs_sha256'])=={name+suffix for name,_,_ in SPECS for suffix in ('-v3-inputs.npz','-v3-outputs.npz')}
        full=root/'allrows-solver-v2';contract=read_json(full/'contract.json');reference=read_json(full/'reference.json')
        with np.load(folder/'normal-v3-outputs.npz') as a:normal={k:a[k].copy() for k in a.files}
        full_solves=full_iterations=preserved=real_checked=synthetic_checked=0
        for record,(name,mask,overflow) in zip(n['scenarios'],SPECS,strict=True):
            with np.load(folder/(name+'-v3-inputs.npz')) as i,np.load(folder/(name+'-v3-outputs.npz')) as a:
                np.testing.assert_array_equal(a['full_mask'],mask);assert record['full_mask']==list(map(bool,mask))
                np.testing.assert_array_equal(a['iterations'],record['iterations']);assert ((a['iterations']>=1)&(a['iterations']<=50)).all()
                assert a['0'].shape==(4,54) and a['1'].shape==(4,37521) and a['2'].shape==(4,54)
                for k in range(6):assert np.isfinite(a[str(k)]).all()
                np.testing.assert_array_equal(a['3'],np.ones(4,np.uint32))
                errors=[]
                for env in range(4):
                    if overflow is not None and env==overflow[0]:
                        count=overflow[1];p=folder/f'overflow-{count}.npz';sources[str(p)]=digest(p)
                        with np.load(p) as expected:
                            for k in range(7):np.testing.assert_array_equal(i['input_'+str(k)][env],expected['input_'+str(k)])
                            for k in range(4):np.testing.assert_array_equal(i['core_'+str(k)][env],expected['core_'+str(k)])
                            wanted=[expected['output_'+str(k)].copy() for k in range(3)]
                        assert np.count_nonzero(i['input_4'][env]<0)==count>64 and mask[env];synthetic_checked+=1
                    else:
                        with np.load(full/f'case-{env}-constraint-inputs.npz') as expected:
                            for k,leaf in enumerate(contract['input_leaves']):np.testing.assert_array_equal(i['input_'+str(k)][env],expected[str(leaf)])
                        with np.load(full/f'case-{env}-newton-inputs.npz') as expected:
                            for k in range(4):np.testing.assert_array_equal(i['core_'+str(k)][env],expected[str(k)])
                        with np.load(full/f'case-{env}-newton-reference.npz') as expected:wanted=[expected[str(k)].copy() for k in range(3)]
                        real_checked+=1
                    for k in range(3):np.testing.assert_allclose(a[str(k)][env],wanted[k],rtol=1e-4,atol=1e-2)
                    error=float(abs(a['0'][env]-wanted[0]).max());errors.append(error)
                    if not (overflow is not None and env==overflow[0]):
                        budget=reference['cases'][env]['max_c_qacc_error']
                        if budget is not None:assert (error+budget)*.005<1e-3
                    if not mask[env] and name!='normal':
                        for k in range(6):np.testing.assert_array_equal(a[str(k)][env],normal[str(k)][env])
                        preserved+=1
                    if mask[env]:full_solves+=1;full_iterations+=int(a['iterations'][env])
                report['scenarios'].append(dict(name=name,passed=True,full_mask=mask,acceleration_errors=errors,synthetic_overflow=overflow))
        assert n['full_constraint_replays']==full_solves==9 and n['full_newton_replays']==full_iterations and n['compact_constraint_replays']==5
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native-v3.json')})
        report.update(passed=True,sources_sha256=sources,environments=24,original_fixture_environments=real_checked,synthetic_overflow_environments=synthetic_checked,full_solves=full_solves,full_iterations=full_iterations,unaffected_lane_checks=preserved,actual_overflow_counts=[65,80],original_fixture_c_budget_preserved=True)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_FALLBACK_AUDIT_PASS',report['environments'],report['unaffected_lane_checks'])


if __name__=='__main__':audit()
