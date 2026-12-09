"""Independent original C audit of full manifolds and compact-vertex CCD."""
import ctypes
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_legacy_native import directory,catalog,schedule


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned C required')
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');jobs,hashes=catalog();plan=schedule(jobs)
    if path.exists():raise FileExistsError('Preserve independent legacy batch audit')
    if not n.get('passed') or n['sources_sha256']!=hashes or not closed(hashes) or [(r['batch_size'],r['job'],r['start'],r['cases']) for r in n['records']]!=plan:raise ValueError('Complete current physical records required')
    scalar=ctypes.POINTER(ctypes.c_double);oracles={};root=DATA/'decplm/mujoco-adaptive'
    for family,name in [('mesh','nativeccd-scene-v1'),('boxmesh','nativeccd-box-scene-v1')]:
        f=ctypes.CDLL(str(root/name/'oracle.so')).oracle;f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];f.restype=ctypes.c_int;oracles[family]=f
    original=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));original.geom_size[:]=original.geom_size.astype('float32').astype('float64');od=mujoco.MjData(original)
    models={}
    for family in ('plane','box'):
        first='<geom name="a" type="plane" size="1 1 .1"/>' if family=='plane' else '<body><freejoint/><geom name="a" type="box" size="1 1 1"/></body>'
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+first+'<body><freejoint/><geom name="b" type="box" size="1 1 1"/></body></worldbody><contact><pair geom1="a" geom2="b" condim="3"/></contact></mujoco>');d=mujoco.MjData(m);mujoco.mj_forward(m,d);models[family]=(m,d)
    report=dict(state='running',passed=False,sources_sha256={**hashes,str(folder/'native.json'):digest(folder/'native.json'),str(__file__):digest(__file__)},records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);total=contacts=0;witnesses=[]
    try:
        for row,(b,j,start,ids) in zip(n['records'],plan,strict=True):
            job=jobs[j];p=folder/row['file']
            if not row['passed'] or digest(p)!=row['output_sha256']:raise ValueError('Actual arrays changed')
            report['sources_sha256'][str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            np.testing.assert_array_equal(v['metadata'],job['metadata']);meta=job['metadata'];pairs=meta[:,:2];slots=job['slots'];errors={k:0. for k in ('dist','pos','frame')};produced=0;maxcount=0
            for e,i in enumerate(ids):
                with np.load(job['files'][i]) as a:
                    np.testing.assert_array_equal(v['position'][e],a['position'].astype('float32'));np.testing.assert_array_equal(v['rotation'][e],a['rotation'].astype('float32'))
                dist=np.ones((len(pairs),slots),dtype='float32');pos=np.zeros((len(pairs),slots,3),dtype='float32');frame=np.broadcast_to(np.eye(3,dtype='float32'),(len(pairs),slots,3,3)).copy();counts=[]
                od.geom_xpos[:]=v['position'][e];od.geom_xmat[:]=v['rotation'][e].reshape(-1,9)
                for k,(first,second) in enumerate(pairs):
                    if job['family'] in models:
                        m,d=models[job['family']];constants=meta[k,2:].copy().view('float64');m.geom_size[:]=constants[:6].reshape(2,3);m.geom_rbound[:]=np.linalg.norm(m.geom_size,axis=1);m.pair_margin[0]=constants[6]
                        d.geom_xpos[:]=v['position'][e,[first,second]];d.geom_xmat[:]=v['rotation'][e,[first,second]].reshape(2,9);mujoco.mj_collision(m,d)
                        count=d.ncon;out=np.c_[d.contact.dist,d.contact.pos,d.contact.frame]
                    else:
                        out=np.full((50,13),np.nan);count=oracles[job['family']](original._address,od._address,int(first),int(second),out.ctypes.data_as(scalar))
                    if not 0<=count<=slots or (job['family'] in oracles and count>1):raise ValueError('Original contact capacity changed')
                    counts.append(count);produced+=count;maxcount=max(maxcount,count)
                    if count:dist[k,:count]=out[:count,0];pos[k,:count]=out[:count,1:4];frame[k,:count]=out[:count,4:].reshape(count,3,3)
                np.testing.assert_array_equal(v['counts'][e,:,0],counts)
                for key,wanted in dict(dist=dist.reshape(-1),pos=pos.reshape(-1,3),frame=frame.reshape(-1,3,3)).items():
                    np.testing.assert_allclose(v[key][e],wanted,rtol=1e-6,atol=2e-7);errors[key]=max(errors[key],float(abs(v[key][e]-wanted).max()))
            if job.get('witness'):
                if maxcount<job['witness']:raise ValueError('Full box manifold lost')
                witnesses.append(dict(batch_size=b,minimum=job['witness'],actual=maxcount))
            total+=b*len(pairs);contacts+=produced;report['records'].append(dict(**row,independent_original_c_verified=True,pair_cases=b*len(pairs),contacts=produced,maximum_contacts=maxcount,errors=errors))
        report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in n['records']),groups=sorted(set(j['group'] for j in jobs)),batch_sizes=[4,16],pair_cases=total,contacts=contacts,capacity_witnesses=witnesses,independent_original_c_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_LEGACY_AUDIT_PASS',report['environments'],total,contacts,witnesses,flush=True)
    return report

if __name__=='__main__':audit()
