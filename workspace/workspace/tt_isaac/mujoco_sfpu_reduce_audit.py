"""Independent exact-order audit of recorded reduction experiments."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    folder=DATA/'decplm/mujoco-adaptive/sfpu-reduce-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent reduction audit')
    n=read_json(folder/'native.json');assert n['passed'] and n['trace_allocation_tracking'] and closed(n['sources_sha256'])
    assert [(r['rows'],r['width']) for r in n['records']]==[(4,64),(216,64),(912,64),(912,256),(11664,256),(208,64),(13312,64),(216,256)]
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)};records=[]
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as a:
            x=a['input'].copy();assert x.dtype==np.float32 and x.shape==(row['rows'],row['width']) and np.isfinite(x).all()
            while x.shape[1]>1:
                half=x.shape[1]//2;x=np.add(x[:,:half],x[:,half:],dtype=np.float32)
            for k in ('expected','original'):np.testing.assert_array_equal(a[k].view(np.uint32),x.view(np.uint32))
            scale=np.sum(np.abs(a['input'].astype('float64')),axis=1,keepdims=True);error=np.abs(a['candidate'].astype('float64')-x);assert np.isfinite(a['candidate']).all() and np.all(error<=1e-6*scale)
            exact=bool(np.array_equal(a['candidate'].view(np.uint32),x.view(np.uint32)))
            maximum_scaled_error=float((error/np.maximum(scale,1e-30)).max())
        timings=row['seconds_per_call'];assert set(timings)=={'original','candidate'} and all(len(v)==3 and min(v)>0 for v in timings.values())
        records.append(dict(rows=row['rows'],width=row['width'],bit_exact=exact,maximum_scaled_error=maximum_scaled_error,original_median_seconds=float(np.median(timings['original'])),candidate_median_seconds=float(np.median(timings['candidate']))))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,scope=n['scope'],cpu_speedup_verified=False,checked_at=now()));print('PAIRWISE_REDUCTION_AUDIT_PASS',len(records))


if __name__=='__main__':main()
