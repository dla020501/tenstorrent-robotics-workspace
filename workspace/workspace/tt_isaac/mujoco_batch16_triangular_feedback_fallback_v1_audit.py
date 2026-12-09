"""Audit all sixteen fallback lanes, overflow, unchanged neighbors and recovery."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-triangular-feedback-fallback-v1';path=folder/'audit.json';n=read_json(folder/'native.json')
    if path.exists():raise FileExistsError('Preserve fallback audit')
    assert n['passed'] and closed(n['sources_sha256']) and n['batch_size']==16 and n['trace_allocation_tracking'] and not n['physics_cpu_fallback']
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    expected_names=['normal',*[f'forced-lane-{i}' for i in range(16)],'forced-alternating','forced-all','overflow-65','overflow-80','recovered']
    assert [r['name'] for r in n['scenarios']]==expected_names and len(n['outputs_sha256'])==44
    arrays={};inputs={}
    for name in expected_names:
        for kind,target in [('inputs',inputs),('outputs',arrays)]:
            p=folder/f'{name}-v3-{kind}.npz';assert digest(p)==n['outputs_sha256'][p.name];sources[str(p)]=digest(p)
            with np.load(p) as z:target[name]={k:z[k].copy() for k in z.files}
    normal=arrays['normal'];full=arrays['forced-all'];maximum=0.;replays=0
    contract=read_json(root/'allrows-solver-v2/contract.json')
    reference=read_json(root/'allrows-solver-v2/reference.json')
    for row in n['scenarios']:
        name=row['name'];a=arrays[name];iv=inputs[name];mask=[False]*16;overflow=None
        if name.startswith('forced-lane-'):mask[int(name.rsplit('-',1)[1])]=True
        elif name=='forced-alternating':mask=[bool(i%2) for i in range(16)]
        elif name=='forced-all':mask=[True]*16
        elif name.startswith('overflow-'):overflow=(15,65) if name=='overflow-65' else (8,80);mask[overflow[0]]=True
        assert row['passed'] and row['full_mask']==mask and a['full_mask'].tolist()==list(map(int,mask)) and a['iterations'].tolist()==row['iterations']
        assert a['1'].shape==(16,37521) and (a['3']==1).all() and np.all((a['iterations']>=1)&(a['iterations']<=50))
        assert all(np.isfinite(v).all() for v in a.values());replays+=sum(mask)
        for lane in range(16):
            if overflow and lane==overflow[0]:
                p=root/'batch-fallback-v1'/f'overflow-{overflow[1]}.npz';sources[str(p)]=digest(p)
                with np.load(p) as z:
                    for i in range(7):assert iv['input_'+str(i)][lane].tobytes()==z['input_'+str(i)].tobytes()
                    for i in range(4):assert iv['core_'+str(i)][lane].tobytes()==z['core_'+str(i)].tobytes()
                    for i in range(3):np.testing.assert_allclose(a[str(i)][lane],z['output_'+str(i)],rtol=1e-4,atol=1e-2)
                assert (iv['input_4'][lane]<0).sum()==overflow[1]
            else:
                for k,v in iv.items():assert v[lane].tobytes()==inputs['normal'][k][lane].tobytes()
                wanted=full if mask[lane] else normal
                for k in [*map(str,range(6)),'iterations']:assert a[k][lane].tobytes()==wanted[k][lane].tobytes(),(name,lane,k)
                p=root/'allrows-solver-v2'/f'case-{lane}-newton-reference.npz';sources[str(p)]=digest(p)
                with np.load(p) as z:
                    for i in range(3):np.testing.assert_allclose(a[str(i)][lane],z[str(i)],rtol=1e-4,atol=1e-2)
                    error=float(abs(a['0'][lane]-z['0']).max());maximum=max(maximum,error)
                budget=reference['cases'][lane]['max_c_qacc_error']
                if budget is not None:assert (error+budget)*.005<1e-3
        if name in ('normal','recovered'):
            for k in normal:assert a[k].tobytes()==normal[k].tobytes()
    assert n['full_constraint_replays']==replays==42 and n['compact_constraint_replays']==21
    write_json(path,dict(passed=True,state='checked',sources_sha256=sources,batch_size=16,scenarios=22,environments=352,individual_fallback_lanes=16,overflow_contacts=[65,80],unaffected_lanes_bit_exact=True,recovery_bit_exact=True,full_constraint_replays=42,full_newton_replays=n['full_newton_replays'],compact_constraint_replays=21,maximum_reference_acceleration_error=maximum,trace_allocation_tracking=True,physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Selected/full contact solver dispatch; original-scene fixtures and synthetic overflow, no integrated batch16 trajectories or speed claim',checked_at=now()))
    print('BATCH16_FALLBACK_AUDIT_PASS',352)

if __name__=='__main__':main()
