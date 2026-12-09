"""Original C trajectory bounds with original routing and iteration equivalence."""
import numpy as np
from .storage import read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_world_native import directory
from .mujoco_batch_world_parallel_direction_native import audit as trajectory_audit


def audit():
    folder=directory();path=folder/'parallel_direction-proof.json'
    if path.exists():raise FileExistsError('Preserve parallel_direction-iteration proof')
    trajectory_audit();a=read_json(folder/'parallel_direction-audit.json');n=read_json(folder/'parallel_direction.json');old=read_json(folder/'collision_parallel.json');proof=read_json(folder/'collision_parallel-proof.json')
    assert a['passed'] and closed(a['sources_sha256']) and proof['passed'] and closed(proof['sources_sha256']) and n['trace_allocation_tracking'] is True
    sources={**a['sources_sha256'],**proof['sources_sha256'],str(folder/'parallel_direction-audit.json'):digest(folder/'parallel_direction-audit.json'),str(folder/'collision_parallel-proof.json'):digest(folder/'collision_parallel-proof.json'),str(__file__):digest(__file__)}
    compact_calls=compact_rounds=full_calls=full_rounds=0;different_iterations=different_routes=0
    for row,previous in zip(n['records'],old['records'],strict=True):
        assert row['step']==previous['step'] and row['forced']==previous['forced']
        with np.load(folder/row['file']) as v,np.load(folder/previous['file']) as expected:
            assert set(v.files)==set(expected.files)
            for key in v.files:
                assert v[key].shape==expected[key].shape and v[key].dtype==expected[key].dtype and v[key].tobytes()==expected[key].tobytes(),key
            counts=v['iterations'];mask=v['full_mask'].astype(bool)
            assert counts.shape==mask.shape==(4,) and ((counts>=1)&(counts<=50)).all()
            assert v['groups'].shape==(4,185) and np.isin(v['groups'],[0,1]).all() and np.isin(v['full_mask'],[0,1]).all()
            if not mask.all():compact_calls+=1;compact_rounds+=int(counts[~mask].max())
            full_calls+=int(mask.sum());full_rounds+=int(counts[mask].sum())
            different_iterations+=int(not np.array_equal(counts,expected['iterations']))
            different_routes+=int(not np.array_equal(v['groups'],expected['groups']) or not np.array_equal(v['full_mask'],expected['full_mask']))
    expected=[64]*6+[compact_calls,compact_rounds,full_calls,full_rounds];assert n['trace_replays']==expected
    write_json(path,dict(state='checked',passed=True,sources_sha256=sources,independent_original_c_verified=True,trace_schedule_verified=True,bit_exact_previous_states=True,original_routing_and_iterations_verified=(different_iterations==different_routes==0),different_iteration_steps=different_iterations,different_routing_steps=different_routes,compact_calls=compact_calls,compact_rounds=compact_rounds,full_calls=full_calls,full_rounds=full_rounds,steps=64,environments=256,captured_programs=10,trace_allocation_tracking=True,trace_replays=expected,maximum_qpos_error=a['maximum_qpos_error'],maximum_qvel_error=a['maximum_qvel_error'],cpu_speedup_verified=False,checked_at=now()))
    print('FUSED_ITERATION_AUDIT_PASS',expected,flush=True)

if __name__=='__main__':audit()
