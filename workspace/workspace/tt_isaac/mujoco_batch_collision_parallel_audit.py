"""Reconstruct every reset/packed slot independently from deterministic inputs."""
import math
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    folder=DATA/'decplm/mujoco-adaptive/collision-parallel-v3';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    p=folder/'native.json';a=read_json(p);assert a['passed'] and a['trace_allocation_tracking'] and closed(a['sources_sha256'])
    assert [r['batch_size'] for r in a['records']]==[1,4,16]
    sources={**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)};rng=np.random.default_rng(20261018);records=[]
    for r in a['records']:
        b=r['batch_size'];raw=[rng.normal(size=(b*12495,w)).astype('float32') for w in (8,8,16)];p=folder/r['file'];assert digest(p)==r['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:
            for i,expected in enumerate((raw[0][:,0].reshape(b,12495),raw[1][:,:3].reshape(b,12495,3),raw[2][:,:9].reshape(b,12495,3,3))):
                actual=z[f'pack_{i}'];assert actual.shape==expected.shape and actual.dtype==expected.dtype and actual.tobytes()==expected.tobytes()
            for i,shape in enumerate(((b*12495,8),(b*12495,8),(b*12495,16),(b,8))):
                expected=np.zeros(shape,dtype='uint32' if i==3 else 'float32')
                if i==0:expected[:,0]=1
                if i==2:expected[:,[0,4,8]]=1
                actual=z[f'reset_{i}'];assert actual.shape==expected.shape and actual.dtype==expected.dtype and actual.tobytes()==expected.tobytes()
        times={}
        for operation in ('pack','reset'):
            v=r[operation];assert v['bit_exact']
            for key in ('original_seconds','parallel_seconds'):assert len(v[key])==3 and all(math.isfinite(t) and t>0 for t in v[key])
            times[operation]=dict(original_seconds=float(np.median(v['original_seconds'])),parallel_seconds=float(np.median(v['parallel_seconds'])))
        records.append(dict(batch_size=b,lanes=r['lanes'],bit_exact=True,times=times))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,contact_slots=12495,environments=21,checked_at=now(),whole_world_verified=False,cpu_speedup_verified=False))
    print('COLLISION_PARALLEL_AUDIT_PASS',records)

if __name__=='__main__':main()
