"""Independent trajectory audit plus exact expected graph replay accounting."""
import numpy as np
from .storage import read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_world_native import directory
from .mujoco_batch_world_trace_native_v2 import audit as trajectory_audit


def audit():
    folder=directory();path=folder/'trace-proof.json'
    if path.exists():raise FileExistsError('Preserve tracked graph audit')
    trajectory_audit();a=read_json(folder/'trace-v2-audit.json');n=read_json(folder/'trace-v2.json')
    assert a['passed'] and closed(a['sources_sha256']) and n['trace_allocation_tracking'] is True
    compact=iterations=full=full_iterations=0
    for row in n['records']:
        with np.load(folder/row['file']) as z:
            mask=z['full_mask'].astype(bool);counts=z['iterations']
            if not mask.all():compact+=1;iterations+=int(counts[~mask].max())
            full+=int(mask.sum());full_iterations+=int(counts[mask].sum())
    expected=[64]*6+[compact,iterations,iterations,full,full_iterations]
    assert n['trace_replays']==expected
    sources={**a['sources_sha256'],str(folder/'trace-v2-audit.json'):digest(folder/'trace-v2-audit.json'),str(__file__):digest(__file__)}
    write_json(path,dict(state='checked',passed=True,sources_sha256=sources,trace_allocation_tracking=True,trace_replays=expected,captured_programs=11,steps=64,environments=256,independent_original_c_verified=True,maximum_qpos_error=a['maximum_qpos_error'],maximum_qvel_error=a['maximum_qvel_error'],cpu_speedup_verified=False,checked_at=now()))
    print('BATCH_WORLD_TRACE_AUDIT_PASS',expected,flush=True)

if __name__=='__main__':audit()
