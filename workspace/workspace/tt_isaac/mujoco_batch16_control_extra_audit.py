"""Unmodified original C contact replay of new per-group device providers."""
import ctypes
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch16_control_extra import directory
from .mujoco_batch16_control_extra_native import schedule,inputs


def audit():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    folder=directory();path=folder/'audit.json';r=read_json(folder/'reference.json');n=read_json(folder/'native.json')
    if path.exists():raise FileExistsError('Preserve extra provider independent audit')
    assert n['passed'] and closed(n['sources_sha256'])
    assert [(v['batch_size'],v['group'],v['start'],v['cases']) for v in n['records']]==[(b,g['group'],s,ids) for b,g,s,ids in schedule(r['groups'])]
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');d=mujoco.MjData(model)
    oracle=ctypes.CDLL(str(folder.parent/'cad-additional-v1/oracle.so')).cad_oracle;ptr=ctypes.POINTER(ctypes.c_double);oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ptr];oracle.restype=ctypes.c_int
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)};report=dict(state='running',passed=False,records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);contacts=pair_cases=0;cached={}
    try:
        for spec in r['groups']:
            fixtures=inputs(folder,r,spec)
            with np.load(folder/(spec['group']+'-metadata.npz')) as a:pairs=a['pairs'].copy()
            for i,(position,rotation) in enumerate(fixtures):
                slots=spec['slots'];count=np.zeros(len(pairs),dtype='uint32');dist=np.ones((len(pairs),slots),dtype='float32');pos=np.zeros((len(pairs),slots,3),dtype='float32');frame=np.broadcast_to(np.eye(3,dtype='float32'),(len(pairs),slots,3,3)).copy()
                d.geom_xpos[:]=position;d.geom_xmat[:]=rotation.reshape(-1,9)
                for j,(first,second) in enumerate(pairs):
                    out=np.full((50,13),np.nan);num=oracle(model._address,d._address,int(first),int(second),out.ctypes.data_as(ptr));assert 0<=num<=slots;count[j]=num
                    if num:dist[j,:num]=out[:num,0];pos[j,:num]=out[:num,1:4];frame[j,:num]=out[:num,4:].reshape(num,3,3)
                if i==1024:assert count[0]==1
                cached[(spec['group'],i)]=(dist.reshape(-1),pos.reshape(-1,3),frame.reshape(-1,3,3),count)
        for row in n['records']:
            p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            errors={k:0. for k in ('dist','pos','frame')}
            for e,i in enumerate(row['cases']):
                expected=cached[(row['group'],i)]
                for k,value in zip(('dist','pos','frame'),expected[:3],strict=True):np.testing.assert_allclose(v[k][e],value,rtol=1e-6,atol=2e-7);errors[k]=max(errors[k],float(abs(v[k][e]-value).max()))
                np.testing.assert_array_equal(v['counts'][e,:,0],expected[3]);np.testing.assert_array_equal(v['counts'][e,:,9],0);contacts+=int(expected[3].sum());pair_cases+=len(expected[3])
            report['records'].append(dict(**row,passed=True,errors=errors))
        report.update(state='checked',passed=True,sources_sha256=sources,environments=sum(r["batch_size"] for r in n["records"]),groups=[s['group'] for s in r['groups']],batch_sizes=[4,16],pair_cases=pair_cases,contacts=contacts,loaded_witnesses=2,independent_original_c_verified=True)
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('EXTRA_CONTACT_AUDIT_PASS',pair_cases,contacts,flush=True)

if __name__=='__main__':audit()
