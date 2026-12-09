"""Independent original C contact generation for every actual batched CAD pair."""
import ctypes
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_cad_native import directory,catalog,schedule


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');groups,hashes=catalog();plan=schedule(groups)
    if path.exists():raise FileExistsError('Preserve independent batch CAD audit')
    if not n.get('passed') or n['sources_sha256']!=hashes or not closed(hashes) or [(r['batch_size'],r['group'],r['start'],r['cases']) for r in n['records']]!=[(b,g['group'],s,ids) for b,g,s,ids in plan]:raise ValueError('All original batch cases required')
    scalar=ctypes.POINTER(ctypes.c_double);oracles={};root=DATA/'decplm/mujoco-adaptive'
    for family,subdir,symbol in [('plane','cplanemesh-v1','plane_oracle'),('additional','cad-additional-v1','cad_oracle'),('convex','nativeccd-noc-v1','oracle')]:
        f=getattr(ctypes.CDLL(str(root/subdir/'oracle.so')),symbol);f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];f.restype=ctypes.c_int;oracles[family]=f
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');data=mujoco.MjData(model)
    report=dict(state='running',passed=False,sources_sha256={**hashes,str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)},records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False)
    total_pairs=total_contacts=0
    try:
        for row,(b,g,start,ids) in zip(n['records'],plan,strict=True):
            p=folder/row['file']
            if not row['passed'] or digest(p)!=row['output_sha256']:raise ValueError('Actual device contact arrays changed')
            report['sources_sha256'][str(p)]=digest(p)
            with np.load(p) as a:actual={k:a[k].copy() for k in a.files}
            with np.load(g['metadata']) as a:pairs=a['pairs'][g['start']:g['stop']].copy()
            slots=g['slots'];errors={k:0. for k in ('dist','pos','frame')};contacts=0
            for e,i in enumerate(ids):
                with np.load(Path(g['folder'])/g['rows'][i]['output_file']) as a:
                    np.testing.assert_array_equal(actual['position'][e],a['position']);np.testing.assert_array_equal(actual['rotation'][e],a['rotation'])
                data.geom_xpos[:]=actual['position'][e];data.geom_xmat[:]=actual['rotation'][e].reshape(-1,9)
                dist=np.ones((len(pairs),slots),dtype='float32');pos=np.zeros((len(pairs),slots,3),dtype='float32');frame=np.broadcast_to(np.eye(3,dtype='float32'),(len(pairs),slots,3,3)).copy();counts=[]
                for j,(first,second) in enumerate(pairs):
                    out=np.full((50,13),np.nan);count=oracles[g['family']](model._address,data._address,int(first),int(second),out.ctypes.data_as(scalar))
                    if not 0<=count<=(3 if g['family']=='plane' else 1):raise ValueError('Original contact capacity changed')
                    counts.append(count);contacts+=count
                    if count:dist[j,:count]=out[:count,0];pos[j,:count]=out[:count,1:4];frame[j,:count]=out[:count,4:].reshape(count,3,3)
                for k,v in dict(dist=dist.reshape(-1),pos=pos.reshape(-1,3),frame=frame.reshape(-1,3,3)).items():
                    np.testing.assert_allclose(actual[k][e],v,rtol=1e-6,atol=2e-7);errors[k]=max(errors[k],float(abs(actual[k][e]-v).max()))
                np.testing.assert_array_equal(actual['counts'][e,:,0],counts)
                for col in (1,9):np.testing.assert_array_equal(actual['counts'][e,:,col],0)
            total_pairs+=b*len(pairs);total_contacts+=contacts
            report['records'].append(dict(**row,independent_original_c_verified=True,pair_cases=b*len(pairs),contacts=contacts,errors=errors))
        report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in n['records']),groups=37,batch_sizes=[4,16],families=['plane','additional','convex'],pair_cases=total_pairs,contacts=total_contacts,independent_original_c_verified=True,scope='37 original CAD groups; original finite single-scene geometry fixtures; full batch collision assembly/dynamics/throughput unverified')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_CAD_AUDIT_PASS',report['environments'],total_pairs,total_contacts,flush=True)
    return report

if __name__=='__main__':audit()
