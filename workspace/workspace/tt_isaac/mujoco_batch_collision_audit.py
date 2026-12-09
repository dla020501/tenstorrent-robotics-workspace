"""Independent broadphase and original C contact replay of all assembled slots."""
import ctypes
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .decplm_replay_probe import BroadphaseOracle
from .mujoco_cbox_layout import expanded_layout
from .mujoco_batch_collision_native_v2 import directory,sources


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native-v2.json')
    if path.exists():raise FileExistsError('Preserve full collision independent audit')
    schedule=[(b,s,[(s+e)%362 for e in range(b)]) for b in (4,16) for s in range(0,362,b)]
    boundaries=[(b,k) for b in (4,16) for k in ('invalid-position','invalid-rotation','recovery')]
    if not n.get('passed') or not closed(n['sources_sha256']) or any(n['sources_sha256'].get(k)!=v for k,v in sources().items()) or [(r['batch_size'],r['start'],r['cases']) for r in n['records']]!=schedule or [(r['batch_size'],r['kind']) for r in n['boundaries']]!=boundaries or not all(r['passed'] for r in n['boundaries']):raise ValueError('Complete current physical collision proof required')
    original=read_json(DATA/'decplm/runtime/schema.json');schema,indices,*_=expanded_layout(original);groups=schema['groups'];ref=read_json(DATA/'decplm/mujoco-broadphase/fused-v1/reference.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:geom=a[str(original['names']['contact.geom'])][indices].copy()
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');d=mujoco.MjData(model)
    oracle=ctypes.CDLL(str(DATA/'decplm/mujoco-adaptive/cad-additional-v1/oracle.so')).cad_oracle;ptr=ctypes.POINTER(ctypes.c_double);oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ptr];oracle.restype=ctypes.c_int
    broadphase=BroadphaseOracle(DATA/'decplm');report=dict(state='running',passed=False,sources_sha256={**n['sources_sha256'],str(folder/'native-v2.json'):digest(folder/'native-v2.json'),str(__file__):digest(__file__)},records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);contacts=0;active_seen=set()
    try:
        for row in n['records']:
            p=folder/row['file']
            if not row['passed'] or digest(p)!=row['output_sha256']:raise ValueError('Actual assembled output changed')
            report['sources_sha256'][str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            np.testing.assert_array_equal(v['status'][:,0],0);errors={k:0. for k in ('dist','pos','frame')};produced=0;union=set()
            for e,i in enumerate(row['cases']):
                with np.load(ref['cases'][i]['file']) as a:
                    np.testing.assert_array_equal(v['position'][e],a['geom_xpos']);np.testing.assert_array_equal(v['rotation'][e],a['geom_xmat'])
                _,flags=broadphase.evaluate(v['position'][e],v['rotation'][e]);np.testing.assert_array_equal(v['groups'][e],flags)
                wanted=dict(dist=np.ones(12495,dtype='float32'),pos=np.zeros((12495,3),dtype='float32'),frame=np.broadcast_to(np.eye(3,dtype='float32'),(12495,3,3)).copy())
                d.geom_xpos[:]=v['position'][e];d.geom_xmat[:]=v['rotation'][e].reshape(-1,9)
                for g,flag in zip(groups,flags,strict=True):
                    if not flag:continue
                    union.add(g['id']);active_seen.add(g['id']);slots=g['slots_per_pair']
                    for start in range(g['contact_start'],g['contact_stop'],slots):
                        first,second=geom[start];out=np.full((50,13),np.nan);count=oracle(model._address,d._address,int(first),int(second),out.ctypes.data_as(ptr))
                        if not 0<=count<=slots:raise ValueError('Original contact capacity exceeded')
                        produced+=count
                        if count:wanted['dist'][start:start+count]=out[:count,0];wanted['pos'][start:start+count]=out[:count,1:4];wanted['frame'][start:start+count]=out[:count,4:].reshape(count,3,3)
                for key,value in wanted.items():np.testing.assert_allclose(v[key][e],value,rtol=1e-6,atol=2e-7);errors[key]=max(errors[key],float(abs(v[key][e]-value).max()))
            if union!=set(row['active_groups']):raise ValueError('Actual dispatched groups mismatch')
            contacts+=produced;report['records'].append(dict(**row,independent_original_c_verified=True,contacts=produced,errors=errors))
            if len(report['records'])%16==0:print('BATCH_COLLISION_C_AUDIT',len(report['records']),flush=True)
        report.update(state='checked',passed=True,environments=732,distinct_original_inputs=362,contact_slots=12495,supported_groups=46,batch_sizes=[4,16],contacts=contacts,active_groups_seen=sorted(active_seen,key=lambda s:int(s[1:])),independent_original_c_verified=True,all_original_slots_verified=True,scope='Complete supported broadphase/contact assembly from original finite geometry; no full batch dynamics or throughput claim')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_COLLISION_AUDIT_PASS',report['environments'],contacts,flush=True)
    return report

if __name__=='__main__':audit()
