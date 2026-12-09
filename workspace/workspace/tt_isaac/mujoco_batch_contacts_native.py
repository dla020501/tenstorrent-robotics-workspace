"""Physical mixed-environment contact packing and isolation checks."""
import fcntl,os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_preconstraint_gather import FIELDS


def native():
    folder=DATA/'decplm/mujoco-adaptive/batch-contacts-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batched contact attempt')
    source=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1';audit=read_json(source/'gather-v2-audit.json');assert audit['passed'] and closed(audit['sources_sha256'])
    schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    sources={**audit['sources_sha256']}
    for p in (Path(__file__),source/'gather-v2-audit.json',ROOT/'tt_isaac/mujoco_batch_contacts_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_contact_select_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_batch_contact_gather_reader.cpp',DATA/'decplm/runtime/schema.json'):sources[str(p)]=digest(p)
    with np.load(source/'metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
    fixtures=[]
    for i in range(33):
        p=full/f'case-{i}-constraint-inputs.npz';sources[str(p)]=digest(p)
        with np.load(p) as a:fixtures.append([a[str(schema['names']['contact.'+k])].copy() for k in FIELDS[:3]])
    report=dict(state='initializing',passed=False,pid=os.getpid(),batches=[],boundaries=[],sources_sha256=sources,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,model_scope='Original nominal full scene metadata shared, distinct dynamic state per environment')
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from types import SimpleNamespace
            from .generated_runtime import device_only
            from .mujoco_batch_contacts_runtime import DeviceBatchContacts
            torch.set_num_threads(1);device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768)
            utils=SimpleNamespace(execute_cpu_hoisted_function=lambda xs,f:f(*xs))
            def execute(runtime,values,name):
                args=[ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for v in values]
                with device_only(utils):out=runtime(*args)
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(FIELDS,out,strict=True)}
                actual.update(mapping=ttnn.to_torch(runtime.mapping).numpy().copy(),status=ttnn.to_torch(runtime.status).numpy().copy(),selection_status=ttnn.to_torch(runtime.selection_status).numpy().copy(),count=ttnn.to_torch(runtime.count).numpy().copy())
                np.savez_compressed(folder/(name+'.npz'),**actual,**{'input_'+k:v for k,v in zip(FIELDS[:3],values,strict=True)})
                for env in range(runtime.batch_size):
                    d=values[0][env];ids=np.flatnonzero(np.isfinite(d)&(d<0));bad=not np.isfinite(d).all() or len(ids)>64
                    np.testing.assert_array_equal(actual['mapping'][env],np.pad(ids[:64],(0,64-min(64,len(ids)))))
                    assert actual['count'][env]==len(ids)
                    np.testing.assert_array_equal(actual['selection_status'][env],np.r_[int(bad),len(ids),int(not np.isfinite(d).all()),np.zeros(5)])
                    if not bad:
                        mapping=actual['mapping'][env]
                        bad=any(not np.isfinite(values[n][env][ids]).all() for n in (1,2))
                    np.testing.assert_array_equal(actual['status'][env],np.r_[int(bad),len(ids),np.zeros(6)])
                    if not bad:
                        for k in FIELDS:
                            expected=(values[FIELDS.index(k)][env] if k in FIELDS[:3] else metadata[k])[mapping]
                            np.testing.assert_array_equal(actual[k][env],expected,err_msg=f'{name} env{env} {k}')
                return actual
            for b in (4,16):
                runtime=DeviceBatchContacts(device,utils,metadata,b)
                for start in range(0,33,b):
                    ids=[(start+e)%33 for e in range(b)];values=[np.stack([fixtures[i][n] for i in ids]) for n in range(3)]
                    name=f'batch-{b}-{start}';execute(runtime,values,name)
                    report['batches'].append(dict(batch_size=b,cases=ids,file=name+'.npz',passed=True));report['state']='running';write_json(path,report)
                    print('BATCH_CONTACTS_NATIVE',b,ids,flush=True)
                for mode in ('mixed-capacity','nonfinite-dist','nonfinite-pos','nonfinite-frame'):
                    values=[np.stack([fixtures[e%33][n] for e in range(b)]) for n in range(3)]
                    if mode=='mixed-capacity':
                        for e,count in enumerate((0,64,65,1)):
                            values[0][e]=1.;values[0][e,:count]=-1.
                    elif mode=='nonfinite-dist':values[0][1,42]=np.nan
                    else:
                        values[0][1,42]=-1.;values[FIELDS.index(mode.removeprefix('nonfinite-'))][1,42]=np.nan
                    name=f'boundary-{b}-{mode}';execute(runtime,values,name);report['boundaries'].append(dict(batch_size=b,name=mode,file=name+'.npz',passed=True))
                values=[np.stack([fixtures[(e+5)%33][n] for e in range(b)]) for n in range(3)]
                execute(runtime,values,f'recovery-{b}')
            report.update(state='checked',passed=True,recovery_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
