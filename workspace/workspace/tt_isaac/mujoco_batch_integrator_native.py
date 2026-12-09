"""Device integration -> shared private-state kinematics; fixture accelerations only."""
import ctypes,fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_integrator import directory as original
from .mujoco_precision_kinematics import directory as fk_directory,OUTPUTS


def directory():return DATA/'decplm/mujoco-adaptive/batch-integrator-v1'


def sources():
    base=original();c=read_json(base/'contract.json');a=read_json(base/'audit.json')
    if not a.get('passed') or not closed(c['sources_sha256']) or a['contract_sha256']!=digest(base/'contract.json'):raise ValueError('Original verified integrator required')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_batch_integrator_runtime.py',ROOT/'tt_isaac/mujoco_batch_kinematics_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_integrator_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_batch_state_reset_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_batch_kinematics_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_precision_kinematics.hpp',base/'contract.json',base/'audit.json',base/'metadata.npz',base/'portable.so',fk_directory()/'metadata.npz']
    return {**c['sources_sha256'],**{str(p):digest(p) for p in paths}}


def native():
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical batch integration attempt')
    base=original();c=read_json(base/'contract.json');n=read_json(base/'native.json');hashes=sources();fixtures=[]
    for spec,row in zip(c['cases'],n['cases'],strict=True):
        if not row['passed'] or digest(base/row['file'])!=row['output_sha256']:raise ValueError('Original device acceleration changed')
        for f in (spec['file'],row['file']):hashes[str(base/f)]=digest(base/f)
        with np.load(base/spec['file']) as a:initial=a['initial'].copy()
        with np.load(base/row['file']) as a:acceleration=a['acceleration'].copy()
        fixtures.append((initial,acceleration))
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,batch_sizes=[4,16],records=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_integrator_runtime import DeviceBatchIntegrator
            from .mujoco_batch_kinematics_runtime import DeviceBatchKinematics
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(base/'metadata.npz') as a:joints=a['joints'].copy()
            with np.load(fk_directory()/'metadata.npz') as a:real,integer=a['real'].copy(),a['integer'].copy()
            port=ctypes.CDLL(str(base/'portable.so')).advance
            double,single,ints=(ctypes.POINTER(t) for t in (ctypes.c_double,ctypes.c_float,ctypes.c_int))
            port.argtypes=[double,single,ctypes.c_int,ints]
            def upload(v):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                expected=np.stack([fixtures[e][0] for e in range(b)])
                integrator=DeviceBatchIntegrator(device,utils,joints,expected)
                fk=DeviceBatchKinematics(device,utils,real,integer,integrator.state)
                # Every original fixture, then persistent accumulation with changing
                # accelerations and selected resets; no diagnostic result feeds back.
                schedule=[('fixture',start) for start in range(0,88,b)]+[('persistent',step) for step in range(64)]
                for kind,index in schedule:
                    ids=[(index+e)%88 for e in range(b)]
                    initial=np.stack([fixtures[i][0] for i in ids]);acc=np.stack([fixtures[i][1] for i in ids])
                    mask=([1]*b if kind=='fixture' or index==0 else [int(e%2==index%2) for e in range(b)] if index in (17,33) else [0]*b)
                    before=ttnn.to_torch(integrator.state).numpy().copy()
                    integrator.reset(initial,mask)
                    after=ttnn.to_torch(integrator.state).numpy().copy()
                    for e in range(b):
                        np.testing.assert_array_equal(after[e],initial[e].view('uint32') if mask[e] else before[e])
                        if mask[e]:expected[e]=initial[e]
                    value=upload(acc)
                    with device_only(utils):
                        output=integrator(value)
                        geometry=fk()
                    ttnn.synchronize_device(device)
                    raw=ttnn.to_torch(integrator.state).numpy().copy().view('float64')
                    actual={name:ttnn.to_torch(v).numpy().copy() for name,v in zip(('time','position','velocity'),output,strict=True)}
                    actual.update({'fk_'+name:ttnn.to_torch(v).numpy().copy() for (name,_),v in zip(OUTPUTS,geometry,strict=True)})
                    actual['fk_raw']=ttnn.to_torch(fk.raw).numpy().copy().view('float64').reshape(b,-1)
                    file=f'b{b}-{kind}-{index}.npz';np.savez(folder/file,initial=initial,acceleration=acc,reset_mask=mask,raw=raw,**actual)
                    row=dict(batch_size=b,kind=kind,index=index,cases=ids,reset_mask=mask,file=file,output_sha256=digest(folder/file),passed=False);report['records'].append(row);write_json(path,report)
                    for e in range(b):port(expected[e].ctypes.data_as(double),acc[e].ctypes.data_as(single),39,joints.ctypes.data_as(ints))
                    np.testing.assert_allclose(raw,expected,rtol=1e-12,atol=1e-12)
                    for name,wanted in (('time',expected[:,111]),('position',expected[:,:57]),('velocity',expected[:,57:111])):np.testing.assert_array_equal(actual[name],wanted.astype('float32'))
                    for a in actual.values():
                        if not np.isfinite(a).all():raise ValueError('Nonfinite integration/kinematics output')
                    row.update(passed=True,raw_error=float(abs(raw-expected).max()));report['state']='running';write_json(path,report)
                print('BATCH_INTEGRATOR_NATIVE',b,flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']),direct_state_handoff=True,reset_isolation_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
