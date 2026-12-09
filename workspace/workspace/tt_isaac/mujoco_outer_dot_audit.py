"""Independent FP32 product and halving-tree checks for both kernel variants."""
import math
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    root=DATA/'decplm/mujoco-adaptive';path=root/'outer-dot-v2/audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    sources={str(Path(__file__)):digest(__file__)};records=[]
    for version in (1,2):
        folder=root/f'outer-dot-v{version}';p=folder/'native.json';a=read_json(p);assert a['passed'] and a['trace_allocation_tracking'] and closed(a['sources_sha256']) and len(a['records'])==8
        sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
        for r in a['records']:
            p=folder/r['file'];assert digest(p)==r['sha256'];sources[str(p)]=digest(p)
            with np.load(p) as z:
                b,m,n,k=r['batch'],r['m'],r['n'],r['k'];assert z['left'].shape==(b,m,k) and z['right'].shape==(b,n,k)
                width=max(32,1<<(k-1).bit_length());v=np.pad((z['left'][:,:,None,:]*z['right'][:,None,:,:]).reshape(b*m*n,k),((0,0),(0,width-k)))
                while v.shape[1]>1:half=v.shape[1]//2;v=v[:,:half]+v[:,half:]
                for key in ('expected','original','candidate'):assert z[key].shape==v.shape and z[key].dtype==v.dtype and z[key].tobytes()==v.tobytes()
            for v in r['seconds_per_call'].values():assert len(v)==3 and all(math.isfinite(x) and x>0 for x in v)
            records.append(dict(version=version,batch=b,m=m,n=n,k=k,bit_exact=True,median_seconds={k:float(np.median(v)) for k,v in r['seconds_per_call'].items()}))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,cases=16,checked_at=now(),physics_integrated=False,cpu_speedup_verified=False));print('OUTER_DOT_AUDIT_PASS',16)

if __name__=='__main__':main()
