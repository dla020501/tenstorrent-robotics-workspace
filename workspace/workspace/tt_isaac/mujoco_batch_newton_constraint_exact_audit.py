"""Independent complete-output equality against the validated separate solver."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-newton-constraint-exact-v1';path=folder/'audit.json';n=read_json(folder/'native.json');previous=root/'batch-newton-parallel-direction-v1';a=read_json(previous/'audit.json')
    if path.exists():raise FileExistsError('Preserve independent fused solver component audit')
    assert n['passed'] and n['trace_allocation_tracking'] and closed(n['sources_sha256']) and a['passed'] and closed(a['sources_sha256'])
    assert [(r['start'],r['cases']) for r in n['batches']]==[(s,[(s+e)%33 for e in range(4)]) for s in range(0,33,4)]
    expected={f'batch-v2-{s}.npz' for s in range(0,33,4)};assert set(n['outputs_sha256'])==expected
    sources={**n['sources_sha256'],**a['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(previous/'audit.json'):digest(previous/'audit.json'),str(Path(__file__)):digest(__file__)}
    for name in sorted(expected):
        p=folder/name;assert digest(p)==n['outputs_sha256'][name];sources[str(p)]=digest(p);sources[str(previous/name)]=digest(previous/name)
        with np.load(p) as v,np.load(previous/name) as old:
            assert set(v.files)==set(old.files)
            for key in v.files:assert v[key].shape==old[key].shape and v[key].dtype==old[key].dtype and v[key].tobytes()==old[key].tobytes(),key
            assert v['expanded_force'].shape==(4,37521)
    assert n['constraint_replays']==9 and n['fused_replays']==54
    write_json(path,dict(state='checked',passed=True,sources_sha256=sources,environments=36,distinct_cases=33,full_force_rows=37521,constraint_replays=9,fused_replays=54,all_outputs_bit_exact=True,cpu_speedup_verified=False,checked_at=now()));print('FUSED_COMPONENT_AUDIT_PASS',flush=True)

if __name__=='__main__':audit()
