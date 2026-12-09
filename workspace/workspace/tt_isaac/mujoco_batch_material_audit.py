"""Independent material and scatter boundary audit with explicit environment isolation."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def audit():
    folder=DATA/'decplm/mujoco-adaptive/batch-material-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve material audit')
    report=dict(passed=False,cases=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    try:
        n=read_json(folder/'native.json');assert n['passed'] and n['state']=='checked'
        sources={**n['sources_sha256'],**{str(folder/k):v for k,v in n['outputs_sha256'].items()}};assert closed(sources)
        names=('normal','overflow','negative-index','too-large-index','duplicate-index','upstream-failure','nonfinite-force','inactive-nan','recovery')
        assert [(r['batch_size'],r['name']) for r in n['cases']]==[(b,k) for b in (4,16) for k in names]
        assert set(n['outputs_sha256'])=={'metadata.npz',*[f'{b}-{k}.npz' for b in (4,16) for k in names]}
        with np.load(folder/'metadata.npz') as a:friction=a['friction'].copy()
        np.testing.assert_array_equal(friction,(1+np.arange(12495*5,dtype=np.float32).reshape(12495,5)/65536).astype(np.float32))
        for b in (4,16):
            for name in names:
                mapping=np.zeros((b,64),np.int32);flags=np.zeros((b,8),np.uint32);force=np.arange(b*228,dtype=np.float32).reshape(b,228)*.125-3.
                for env in range(b):
                    count=(0,1,64,17)[env%4];flags[env,1]=count;mapping[env,:count]=np.linspace(env,12494-env,count,dtype=np.int32)
                if name=='overflow':flags[1,1]=65
                elif name=='negative-index':mapping[1,0]=-1
                elif name=='too-large-index':mapping[1,0]=12495
                elif name=='duplicate-index':flags[1,1]=2;mapping[1,:2]=7
                elif name=='upstream-failure':flags[1,0]=1
                elif name=='nonfinite-force':force[1,0]=np.nan
                elif name=='inactive-nan':force[1,-1]=np.nan
                with np.load(folder/f'{b}-{name}.npz') as a:
                    for key,value in (('mapping',mapping),('flags',flags),('force',force)):np.testing.assert_array_equal(a[key],value)
                    for env in range(b):
                        count=int(flags[env,1]);ids=mapping[env,:min(count,64)]
                        bad=bool(flags[env,0] or count>64 or (ids<0).any() or (ids>=12495).any() or (np.diff(ids)<=0).any())
                        force_bad=bad or not np.isfinite(force[env,:36+3*min(count,64)]).all()
                        np.testing.assert_array_equal(a['gather_status'][env],[int(bad),count,0,0,0,0,0,0]);np.testing.assert_array_equal(a['status'][env],[int(force_bad),count,0,0,0,0,0,0])
                        if bad:assert np.isnan(a['selected'][env]).all()
                        else:
                            expected=np.ones((64,5),np.float32);expected[:count]=friction[ids];np.testing.assert_array_equal(a['selected'][env],expected)
                        if force_bad:assert np.isnan(a['expanded'][env]).all()
                        else:
                            expected=np.zeros(37521,np.float32);rows=np.r_[np.arange(36),36+(3*ids[:,None]+np.arange(3)).ravel()];expected[rows]=force[env,:len(rows)];np.testing.assert_array_equal(a['expanded'][env],expected)
                report['cases'].append(dict(batch_size=b,name=name,passed=True))
        sources.update({str(p):digest(p) for p in (Path(__file__),folder/'native.json')})
        report.update(passed=True,sources_sha256=sources,batch_sizes=[4,16],environments=180,error_isolation_verified=True,recovery_verified=True,full_force_rows=37521)
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_MATERIAL_AUDIT_PASS',report['environments'])


if __name__=='__main__':audit()
