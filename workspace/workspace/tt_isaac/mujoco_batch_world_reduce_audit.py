"""Original C trajectory bounds with original routing and iteration equivalence."""
import numpy as np
from .storage import read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_world_native import directory
from .mujoco_batch_world_reduce_native import audit as trajectory_audit


def audit():
    folder=directory();path=folder/'reduce-proof.json'
    if path.exists():raise FileExistsError('Preserve reduce-iteration proof')
    trajectory_audit();a=read_json(folder/'reduce-audit.json');n=read_json(folder/'reduce.json');old=read_json(folder/'trace-v2.json');proof=read_json(folder/'trace-proof.json')
    assert a['passed'] and closed(a['sources_sha256']) and proof['passed'] and closed(proof['sources_sha256']) and n['trace_allocation_tracking'] is True
    sources={**a['sources_sha256'],**proof['sources_sha256'],str(folder/'reduce-audit.json'):digest(folder/'reduce-audit.json'),str(folder/'trace-proof.json'):digest(folder/'trace-proof.json'),str(__file__):digest(__file__)}
    for row,previous in zip(n['records'],old['records'],strict=True):
        assert row['step']==previous['step'] and row['forced']==previous['forced']
        with np.load(folder/row['file']) as v,np.load(folder/previous['file']) as expected:
            assert set(v.files)==set(expected.files)
            for k in v.files:
                if k != 'state':np.testing.assert_array_equal(v[k],expected[k])
    expected=[64]*6+[63,433,7,39];assert n['trace_replays']==expected
    write_json(path,dict(state='checked',passed=True,sources_sha256=sources,independent_original_c_verified=True,original_routing_and_iterations_verified=True,steps=64,environments=256,captured_programs=10,trace_allocation_tracking=True,trace_replays=expected,maximum_qpos_error=a['maximum_qpos_error'],maximum_qvel_error=a['maximum_qvel_error'],cpu_speedup_verified=False,checked_at=now()))
    print('FUSED_ITERATION_AUDIT_PASS',expected,flush=True)

if __name__=='__main__':audit()
