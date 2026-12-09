"""Reproduce graph pruning and independently check preserved force recordings."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_force_only_export import prune


def main():
    base=DATA/'decplm';folder=base/'mujoco-adaptive/batch-force-only-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve force-only audit')
    n=read_json(folder/'native.json');export=read_json(folder/'export.json')
    assert n['passed'] and n['bit_exact_force'] and n['trace_allocation_tracking'] and n['trace_replays']==[4,4] and closed(n['sources_sha256'])
    original=base/'parameterized-core/batch4/fwd_acceleration/codegen/graph_0/main.py';code,selection,stats=prune(original.read_text())
    assert code==(folder/'codegen/graph_0/main.py').read_text() and selection==export['input_selection']==[0,1,2,3,4,6,7,8] and stats==export['statistics']
    assert [(r['rotation'],r['cases']) for r in n['records']]==[(i,[(j+i)%4 for j in range(4)]) for i in range(4)]
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as a:
            assert a['original'].shape==a['candidate'].shape==(4,54) and a['candidate'].dtype==np.float32 and np.isfinite(a['candidate']).all()
            np.testing.assert_array_equal(a['original'].view(np.uint32),a['candidate'].view(np.uint32))
    write_json(path,dict(passed=True,sources_sha256=sources,environments=16,distinct_inputs=4,bit_exact_force=True,trace_replays=[4,4],input_selection=selection,statistics=stats,discarded_qacc_removed=True,physics_verified=False,cpu_speedup_verified=False,checked_at=now()));print('FORCE_ONLY_AUDIT_PASS',stats)


if __name__=='__main__':main()
