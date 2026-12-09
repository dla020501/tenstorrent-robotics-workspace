"""Tensor patch preparation against independent persistent C++ source state."""
from pathlib import Path
import os
import traceback

import numpy as np

from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .decplm_patch_reference import checked_reference

BATCH=128
INPUTS=('contacts','contact_valid','poses','previous','previous_valid','settings')
OUTPUTS=('packed','valid','cookie_valid','membership','meta','cookie_values')


def checked_tensor_reference(directory=None):
    directory=Path(directory or DATA/'decplm/tgs-contact')
    checked_reference(directory)
    report=read_json(directory/'tensor-reference.json',{})
    if not (report.get('passed') and report.get('full_scene_steps')==8 and report.get('manager_count')==2402
            and report.get('batch')==BATCH and report.get('behavior_cases',0)>=20
            and report.get('source_reference_sha256')==digest(directory/'reference.json')):
        raise ValueError('Require complete current independent tensor patch preparation evidence')
    scene=report.get('full_scene',[]);behavior=report.get('behavior',[])
    files=[]
    if len(scene)!=8 or not behavior or not all(case.get('passed') for case in behavior):
        raise ValueError('Incomplete tensor patch scene/behavior coverage')
    files.extend(case['file'] for case in behavior)
    for step,entry in enumerate(scene):
        batches=entry.get('batches',[])
        if not (entry.get('passed') and entry.get('step')==step and entry.get('managers')==2402
                and len(batches)==(2402+BATCH-1)//BATCH):
            raise ValueError('Incomplete tensor patch scene coverage')
        for index,batch in enumerate(batches):
            if not (batch.get('passed') and batch.get('first_manager')==index*BATCH
                    and batch.get('managers')==min(BATCH,2402-index*BATCH)):
                raise ValueError('Incomplete tensor patch manager coverage')
            files.append(batch['file'])
    if len(files)!=len(set(files)) or set(files)!=set(report.get('fixtures_sha256',{})):
        raise ValueError('Incomplete tensor patch fixture coverage')
    for name,sha in report['inputs_sha256'].items():
        if not Path(name).is_file() or digest(name)!=sha:raise ValueError('Tensor patch evidence source changed: '+name)
    for name,sha in report['fixtures_sha256'].items():
        if Path(name).name!=name or not (directory/'tensor-fixtures'/name).is_file() or digest(directory/'tensor-fixtures'/name)!=sha:
            raise ValueError('Tensor patch fixture changed: '+name)
    return report


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from . import jax_friction_patches as tensor
    from . import physx_patch_oracle as cpp
    root=DATA/'decplm';directory=root/'tgs-contact';source=checked_reference(directory)
    fixtures=directory/'tensor-fixtures';fixtures.mkdir(exist_ok=True)
    report=dict(state='checking',passed=False,batch=BATCH,full_scene=[],behavior=[],
        native_execution_verified=False,patch_task_runtime_verified=False,complete_physx_tgs_verified=False,
        task_success=False,source_reference_sha256=digest(directory/'reference.json'),
        inputs_sha256={str(p):digest(p) for p in (Path(__file__),Path(tensor.__file__))},
        scope='All original shape-pair managers through fixed-shape tensor patch memory/preparation against unchanged C++ source; CPU tensor execution, no native/TGS credit')
    path=directory/'tensor-reference.json';write_json(path,report)
    fn=jax.jit(tensor.function())
    files=[]
    def empty():
        poses=np.zeros((BATCH,2,7),np.float32);poses[:,:,6]=1
        return dict(contacts=np.zeros((BATCH,4,11),np.float32),contact_valid=np.zeros((BATCH,4),np.float32),
            poses=poses,previous=np.zeros((BATCH,32,28),np.float32),previous_valid=np.zeros((BATCH,32),np.float32),
            settings=np.tile(np.array([.025,.04,0,0],np.float32),(BATCH,1)))
    def expectations():
        return dict(packed=np.zeros((BATCH,32,41),np.float32),valid=np.zeros((BATCH,32),np.float32),
            cookie_valid=np.zeros((BATCH,32),np.float32),membership=np.full((BATCH,4),-1,np.float32),meta=np.zeros((BATCH,4),np.float32),
            cookie_values=np.zeros((BATCH,32,28),np.float32))
    def put(result,expected,index):
        n=len(result['packed']);expected['packed'][index,:n]=result['packed'];expected['valid'][index,:n]=1
        expected['cookie_valid'][index,:n]=(result['packed'][:,31]>0).astype(np.float32)
        expected['cookie_values'][index,:n]=result['packed'][:,:28]
        expected['membership'][index,:len(result['membership'])]=result['membership']
        expected['meta'][index]=[n,result['contact_patch_count'],result['overflow'],result['reused']]
    def check(name,values,expected):
        actual=[np.asarray(x) for x in fn(*[values[k] for k in INPUTS])]
        errors=[]
        for key,got in zip(OUTPUTS,actual):
            np.testing.assert_allclose(got,expected[key],rtol=3e-6,atol=3e-6,err_msg=name+'/'+key)
            if key not in {'packed','cookie_values'}:np.testing.assert_array_equal(got,expected[key],err_msg=name+'/'+key)
            errors.append(float(np.max(np.abs(got-expected[key]))))
        np.testing.assert_array_equal(actual[0][:,:,[0,1,2,31,32,33,40]],expected['packed'][:,:,[0,1,2,31,32,33,40]])
        file=name+'.npz';np.savez(fixtures/file,**values,**{'output.'+k:v for k,v in expected.items()})
        files.append(file);return dict(file=file,passed=True,max_errors=errors)
    try:
        lib,report['cpp_oracle']=cpp.build(directory)
        # Pack all source behavior fixtures supported by this scene's four-slot
        # manifold ABI into one batch, retaining their distinct COM frames/cache.
        values=empty();expected=expectations();case_names=[]
        for name in source['fixtures_sha256']:
            with np.load(directory/name) as a:
                c=a['contacts'].copy()
                if len(c)>4:continue
                i=len(case_names);n=len(c);cache=a['previous'].copy();settings=a['settings'].copy()
                values['contacts'][i,:n]=c;values['contact_valid'][i,:n]=1;values['poses'][i]=a['poses']
                values['previous'][i,:len(cache)]=cache;values['previous_valid'][i,:len(cache)]=1;values['settings'][i]=settings
                from .physx_friction_patches import Patch
                result=cpp.prepare(lib,c,a['poses'],[Patch(v.copy()) for v in cache],
                    correlation_distance=settings[0],friction_offset=settings[1],rest_distance=settings[2],disable_strong=bool(settings[3]))
                put(result,expected,i);case_names.append(name)
        # A full inherited cookie can overflow even this scene's four contact
        # slots. Also exercise stable compaction of a sparse tensor cookie.
        for label,sparse in [('full_cache_overflow',False),('sparse_cookie_compaction',True)]:
            i=len(case_names);p=np.zeros((2,7),np.float32);p[:,6]=1
            cache=[]
            for j in range(3 if sparse else 32):
                v=np.zeros(28,np.float32);v[2]=1;v[3:6]=[j+1,.4,0];v[8]=v[11]=v[27]=1
                cache.append(Patch(v))
            c=np.zeros((4,11),np.float32);c[:,5]=1;c[:,7:9]=[3 if sparse else 33,.4]
            values['contacts'][i]=c;values['contact_valid'][i]=1;values['poses'][i]=p
            for old,j in zip(cache,[0,5,31] if sparse else range(32)):
                values['previous'][i,j]=old.values;values['previous_valid'][i,j]=1
            result=cpp.prepare(lib,c,p,cache);put(result,expected,i);case_names.append(label)
        report['behavior'].append(dict(**check('behavior',values,expected),source_cases=case_names))
        report['behavior_cases']=len(case_names)

        m=mujoco.MjModel.from_binary_path(str(root/'interval-wrenches/connected/properties.mjb'));d=mujoco.MjData(m)
        schema=read_json(root/'runtime/schema.json')
        with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
        keys,inverse=np.unique(pairs,axis=0,return_inverse=True);indices=[np.where(inverse==i)[0] for i in range(len(keys))]
        assert max(map(len,indices))<=4
        body_ids=m.geom_bodyid[keys][:,::-1]
        with np.load(root/'materials/pairs-1.npz') as a:coefficients=a['full_reference'].copy()
        cookies=[[] for _ in keys]
        for step in range(8):
            if step==4:cookies=[[] for _ in keys]
            with np.load(root/f'interval-wrenches/connected/step-{step}.npz') as a:
                d.qpos[:]=a['before.qpos'];mujoco.mj_fwdPosition(m,d)
                all_c=np.c_[a['contact.pos'],a['contact.frame'][:,0,:],a['contact.dist'],coefficients,np.zeros(len(pairs))].astype(np.float32)
            quats=np.empty((m.nbody,4))
            for i in range(m.nbody):mujoco.mju_mat2Quat(quats[i],d.ximat[i])
            poses=np.c_[d.xipos,quats[:,[1,2,3,0]]].astype(np.float32)
            entries=[]
            for start in range(0,len(keys),BATCH):
                values=empty();expected=expectations()
                for j,manager in enumerate(range(start,min(start+BATCH,len(keys)))):
                    slots=indices[manager];active_slots=slots[all_c[slots,6]<np.float32(1e-5)]
                    c=all_c[active_slots];p=poses[body_ids[manager]];cache=cookies[manager]
                    values['contacts'][j,:len(c)]=c;values['contact_valid'][j,:len(c)]=1;values['poses'][j]=p
                    values['previous'][j,:len(cache)]=np.array([x.values for x in cache],np.float32).reshape(-1,28)
                    values['previous_valid'][j,:len(cache)]=1
                    result=cpp.prepare(lib,c,p,cache);put(result,expected,j);cookies[manager]=result['cookie']
                entries.append(dict(first_manager=start,managers=min(BATCH,len(keys)-start),
                    **check(f'full-{step}-{start//BATCH:02d}',values,expected)))
            entry=dict(step=step,passed=True,managers=len(keys),batches=entries);report['full_scene'].append(entry)
            write_json(path,report);print('FULL_TENSOR_PATCH_STEP',step,len(keys),len(entries),flush=True)
        report.update(state='checked',passed=True,full_scene_steps=8,manager_count=len(keys),pair_slots=len(pairs),
                      fixtures_sha256={name:digest(fixtures/name) for name in files})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
    checked_tensor_reference(directory)
    print('FULL_TENSOR_PATCH_REFERENCE_PASS',len(files),flush=True)
    return report


if __name__=='__main__':reference()
