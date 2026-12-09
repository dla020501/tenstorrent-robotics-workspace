"""Physical selected-input gather proof, independent of constraint graph credit."""
import fcntl,os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_preconstraint_gather import FIELDS,STATIC_FIELDS


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1';path=folder/'gather-v2-native.json'
    if path.exists():raise FileExistsError('Preserve physical selected-input attempt')
    r=read_json(folder/'reference.json',{})
    if not r.get('passed') or len(r.get('cases',[]))!=33 or not closed(r['sources_sha256']) or not closed(r['inputs_sha256']) or not closed({str(folder/k):v for k,v in r['outputs_sha256'].items()}):raise ValueError('Current complete CPU constraint input proof required')
    source=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';schema=read_json(DATA/'decplm/runtime/schema.json')
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],boundaries=[],physics_cpu_fallback=False,
        sources_sha256={**r['sources_sha256'],**r['inputs_sha256'],**{str(p):digest(p) for p in (Path(__file__),folder/'reference.json',folder/'metadata.npz',ROOT/'tt_isaac/mujoco_preconstraint_gather_runtime_v2.py',ROOT/'tt_isaac/kernels/mujoco_preconstraint_gather_reader_v2.cpp')}},
        connected_physics_verified=False,speedup_verified=False)
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_preconstraint_gather_runtime_v2 import DeviceSelectedContactInputs
            torch.set_num_threads(1)
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768)
            with np.load(folder/'metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
            gather=DeviceSelectedContactInputs(device,None,metadata)
            def upload(value):
                value=np.ascontiguousarray(value)
                return ttnn.from_torch(torch.from_numpy(value),dtype=ttnn.int32 if value.dtype==np.int32 else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            # Use the existing guard's utility surface, without any CPU physics callback.
            from types import SimpleNamespace
            utils=SimpleNamespace(execute_cpu_hoisted_function=lambda inputs,function:function(*inputs))
            def execute(values,mapping,flags):
                inputs=[upload(v) for v in (*values,mapping.reshape(1,64),flags.reshape(1,8))]
                with device_only(utils):result=gather(*inputs)
                return [ttnn.to_torch(v).numpy().copy() for v in result],ttnn.to_torch(gather.status).numpy().ravel().copy()
            report['state']='running'
            for i in range(33):
                with np.load(source/f'case-{i}-constraint-inputs.npz') as a:values=[a[str(schema['names']['contact.'+k])].copy() for k in FIELDS[:3]]
                with np.load(folder/f'case-{i}-inputs.npz') as a:
                    mapping=a['mapping'].copy();count=int(a['13']);expected=[a[str(n)].copy() for n in range(4,13)]
                flags=np.r_[0,count,np.zeros(6)].astype(np.int32)
                actual,status=execute(values,mapping,flags)
                np.testing.assert_array_equal(status,flags)
                for field,x,y in zip(FIELDS,actual,expected,strict=True):np.testing.assert_array_equal(x,y,err_msg=field)
                np.savez_compressed(folder/f'gather-v2-native-{i}.npz',**dict(zip(FIELDS,actual,strict=True)),status=status)
                report['cases'].append(dict(case=i,passed=True,contacts=count));write_json(path,report)
                print('CONTACT_INPUT_GATHER_NATIVE',i,flush=True)
            finite=[v.copy() for v in values]
            for name,count in (('empty',0),('capacity',64)):
                mapping=np.zeros(64,np.int32) if count==0 else np.linspace(0,12494,64,dtype=np.int32)
                actual,status=execute(finite,mapping,np.r_[0,count,np.zeros(6)].astype(np.int32))
                np.testing.assert_array_equal(status,np.r_[0,count,np.zeros(6)])
                for field,x in zip(FIELDS,actual,strict=True):
                    original=finite[FIELDS.index(field)] if field in FIELDS[:3] else metadata[field]
                    np.testing.assert_array_equal(x,original[mapping])
                np.savez_compressed(folder/f'gather-v2-boundary-{name}.npz',**dict(zip(FIELDS,actual,strict=True)),status=status,mapping=mapping)
                report['boundaries'].append(dict(name=name,passed=True))
            for name in ('overflow','invalid-index','fallback','nonfinite-dist','nonfinite-pos','nonfinite-frame'):
                values=[v.copy() for v in finite];mapping=np.zeros(64,np.int32);flags=np.r_[0,1,np.zeros(6)].astype(np.int32)
                if name=='overflow':flags[1]=65
                elif name=='invalid-index':mapping[0]=-1
                elif name=='fallback':flags[0]=1
                else:values[FIELDS.index(name.removeprefix('nonfinite-'))].reshape(12495,-1)[0,0]=np.nan
                actual,status=execute(values,mapping,flags)
                if status[0]!=1:raise ValueError('Invalid selected input silently accepted')
                np.savez_compressed(folder/f'gather-v2-boundary-{name}.npz',**dict(zip(FIELDS,actual,strict=True)),status=status)
                report['boundaries'].append(dict(name=name,passed=True))
            actual,status=execute(finite,np.zeros(64,np.int32),np.r_[0,1,np.zeros(6)].astype(np.int32))
            np.testing.assert_array_equal(status,np.r_[0,1,np.zeros(6)])
            for field,x in zip(FIELDS,actual,strict=True):
                original=finite[FIELDS.index(field)] if field in FIELDS[:3] else metadata[field]
                np.testing.assert_array_equal(x,np.repeat(original[:1],64,axis=0))
            np.savez_compressed(folder/'gather-v2-recovery.npz',**dict(zip(FIELDS,actual,strict=True)),status=status)
            report.update(state='checked',passed=True,recovery_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('gather-v2-*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
