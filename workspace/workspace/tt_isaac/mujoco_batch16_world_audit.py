"""Audit every batch16 state, routing flag and count against original C and batch4."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-world-v1';path=folder/'proof.json'
    if path.exists():raise FileExistsError('Preserve full trajectory proof')
    n=read_json(folder/'native.json');c=read_json(folder/'audit.json');old=root/'batch-world-v1';o=read_json(old/'outer_dot.json');a=read_json(old/'outer_dot-proof.json')
    assert all(v['passed'] and closed(v['sources_sha256']) for v in (n,c,o,a))
    assert n['steps']==64 and n['environments']==1024 and n['initial_cases']==[0,4,8,12]*4 and n['trace_allocation_tracking'] and not n['physics_cpu_fallback']
    assert c['independent_original_c_verified'] and c['maximum_qpos_error']<1e-4 and c['maximum_qvel_error']<1e-3
    sources={**c['sources_sha256'],**a['sources_sha256'],str(Path(__file__)):digest(__file__)}
    for p in (folder/'native.json',folder/'audit.json',old/'outer_dot.json',old/'outer_dot-proof.json'):sources[str(p)]=digest(p)
    full_calls=0;rounds=0
    for row,previous in zip(n['records'],o['records'],strict=True):
        assert row['step']==previous['step']
        for base,r in ((folder,row),(old,previous)):
            p=base/r['file'];assert digest(p)==r['sha256'];sources[str(p)]=digest(p)
        with np.load(folder/row['file']) as z,np.load(old/previous['file']) as reference:
            assert set(z.files)==set(reference.files)
            for key in z.files:
                expected=np.concatenate([reference[key]]*4,axis=0)
                assert z[key].dtype==expected.dtype and z[key].shape==expected.shape and z[key].tobytes()==expected.tobytes(),(row['step'],key)
            mask=z['full_mask'].astype(bool);full_calls+=int(mask.sum())
            if not mask.all():rounds+=int(z['iterations'][~mask].max())
    assert n['trace_replays']==[64]*6+[63,rounds,full_calls,156],n['trace_replays']
    write_json(path,dict(passed=True,sources_sha256=sources,batch_size=16,steps=64,environments=1024,distinct_initial_states=4,bit_exact_batch4=True,independent_original_c_verified=True,maximum_qpos_error=c['maximum_qpos_error'],maximum_qvel_error=c['maximum_qvel_error'],trace_allocation_tracking=True,captured_programs=10,trace_replays=n['trace_replays'],complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Sixteen physical lanes repeating four initial states; wider control/reset trajectories, throughput and policy task success pending',checked_at=now()))
    print('BATCH16_WORLD_PROOF_PASS',1024,n['trace_replays'])

if __name__=='__main__':main()
