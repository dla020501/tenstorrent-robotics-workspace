"""Native batch FK verification against all saved original C poses."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_kinematics import directory as source_directory,OUTPUTS


def directory():return DATA/'decplm/mujoco-adaptive/batch-kinematics-v1'


def sources():
    base=source_directory();c=read_json(base/'contract.json');a=read_json(base/'audit.json')
    if not a.get('passed') or not closed(c['sources_sha256']) or a['contract_sha256']!=digest(base/'contract.json'):
        raise ValueError('Verified original C kinematic reference required')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_batch_kinematics_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_kinematics_reader.cpp',base/'contract.json',base/'audit.json',base/'metadata.npz']
    return {**c['sources_sha256'],**{str(p):digest(p) for p in paths}}


def native():
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native-v2.json'
    if path.exists():raise FileExistsError('Preserve native batch kinematics attempt')
    hashes=sources();base=source_directory();contract=read_json(base/'contract.json');device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,batches=[],batch_sizes=[4,16],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_kinematics_runtime import DeviceBatchKinematics
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(base/'metadata.npz') as a:real,integer=a['real'].copy(),a['integer'].copy()
            def upload(a):return ttnn.from_torch(torch.from_numpy(a.copy()),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for b in report['batch_sizes']:
                state=upload(np.zeros((b,224),dtype='uint32'));program=DeviceBatchKinematics(device,utils,real,integer,state)
                for start in range(0,len(contract['cases']),b):
                    ids=[(start+i)%len(contract['cases']) for i in range(b)];qpos=[];expected=[]
                    for i in ids:
                        with np.load(base/contract['cases'][i]['file']) as a:qpos.append(a['qpos'].copy());expected.append(a['expected'].copy())
                    qpos=np.stack(qpos);expected=np.stack(expected)
                    initial=np.concatenate([qpos,np.zeros((b,55))],axis=1).astype('float64')
                    ttnn.copy(upload(initial.view('uint32')),state)
                    with device_only(utils):outputs=program()
                    ttnn.synchronize_device(device)
                    raw=ttnn.to_torch(program.raw).numpy().copy().view('float64').reshape(b,-1)
                    actual={name:ttnn.to_torch(value).numpy().copy() for (name,_),value in zip(OUTPUTS,outputs,strict=True)}
                    np.testing.assert_array_equal(ttnn.to_torch(state).numpy(),initial.view('uint32'))
                    file=f'b{b}-{start}-v2.npz';np.savez(folder/file,input_qpos=qpos,raw=raw,**actual)
                    row=dict(batch_size=b,start=start,cases=ids,file=file,output_sha256=digest(folder/file),passed=False);report['batches'].append(row);write_json(path,report)
                    np.testing.assert_allclose(raw[:,:expected.shape[1]],expected,rtol=1e-12,atol=1e-12)
                    np.testing.assert_array_equal(raw[:,expected.shape[1]:],0.)
                    for field in contract['layout']['outputs']:
                        name,shape,offset=field['name'],field['shape'],field['offset'];size=int(np.prod(shape))
                        wanted=expected[:,offset:offset+size].reshape((b,*shape)).astype('float32')
                        np.testing.assert_allclose(actual[name],wanted,rtol=1e-6,atol=2e-7)
                    row.update(passed=True,raw_error=float(abs(raw[:,:expected.shape[1]]-expected).max()));report['state']='running';write_json(path,report)
                print('BATCH_KINEMATICS_NATIVE',b,flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['batches']),distinct_cases=len(contract['cases']))
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
