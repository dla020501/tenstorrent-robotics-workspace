"""Check every batch16 compact solver output against validated batch4 and C budgets."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-solver-opt-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    previous=root/'batch-newton-outer-dot-v1';old=read_json(previous/'native.json');proof=read_json(previous/'audit.json');n=read_json(folder/'native.json')
    assert proof['passed'] and closed(proof['sources_sha256']) and n['passed'] and closed(n['sources_sha256']) and n['trace_allocation_tracking'] and n['batch_size']==16 and not n['physics_cpu_fallback']
    sources={**proof['sources_sha256'],**n['sources_sha256'],str(previous/'native.json'):digest(previous/'native.json'),str(previous/'audit.json'):digest(previous/'audit.json'),str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    expected={}
    for row in old['batches']:
        p=previous/f"batch-v2-{row['start']}.npz";assert digest(p)==old['outputs_sha256'][p.name];sources[str(p)]=digest(p)
        with np.load(p) as z:
            for lane,case in enumerate(row['cases']):expected.setdefault(case,{k:z[k][lane].copy() for k in z.files})
    assert set(expected)==set(range(33))
    assert [(r['start'],r['cases']) for r in n['batches']]==[(s,[(s+e)%33 for e in range(16)]) for s in (0,16,32)]
    assert set(n['outputs_sha256'])=={f'batch-v2-{s}.npz' for s in (0,16,32)}
    full=root/'allrows-solver-v2';reference=read_json(full/'reference.json');sources[str(full/'reference.json')]=digest(full/'reference.json')
    errors=[];fields=None;rounds=0
    for row in n['batches']:
        p=folder/f"batch-v2-{row['start']}.npz";assert digest(p)==n['outputs_sha256'][p.name];sources[str(p)]=digest(p)
        with np.load(p) as z:
            fields=sorted(z.files);assert z['expanded_force'].shape==(16,37521) and (z['3']==1).all()
            assert (z['status'][:,0]==0).all() and (z['contact_status'][:,0]==0).all()
            assert z['iterations'].tolist()==row['iterations'];rounds+=int(z['iterations'].max())
            for lane,case in enumerate(row['cases']):
                e=expected[case];assert set(z.files)==set(e)
                for key in z.files:
                    actual=z[key][lane];assert np.isfinite(actual).all() and actual.shape==e[key].shape and actual.dtype==e[key].dtype and actual.tobytes()==e[key].tobytes(),(row['start'],lane,case,key)
                p=full/f'case-{case}-newton-reference.npz';sources[str(p)]=digest(p)
                with np.load(p) as original:
                    error=float(abs(z['0'][lane]-original['0']).max());np.testing.assert_allclose(z['0'][lane],original['0'],rtol=1e-4,atol=1e-2);np.testing.assert_allclose(z['expanded_force'][lane],original['1'],rtol=1e-4,atol=1e-2)
                budget=reference['cases'][case]['max_c_qacc_error']
                if budget is not None:assert (error+budget)*.005<1e-3
                errors.append(error)
    assert n['constraint_replays']==3 and n['fused_replays']==rounds
    write_json(path,dict(passed=True,state='checked',sources_sha256=sources,batch_size=16,environments=48,distinct_cases=33,fields=fields,all_outputs_bit_exact=True,trace_allocation_tracking=True,constraint_replays=3,fused_replays=rounds,maximum_reference_acceleration_error=max(errors),full_force_rows=37521,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Live selected contacts to compact constraints and Newton, original full force restoration; batch16 mixed fallback and complete trajectories pending',checked_at=now()))
    print('BATCH16_SOLVER_AUDIT_PASS',48,len(fields),rounds)

if __name__=='__main__':main()
