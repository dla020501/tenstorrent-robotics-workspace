"""Complete batch broadphase and direct device FK geometry handoff."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_kinematics import directory as fk_directory,OUTPUTS


def directory():return DATA/'decplm/mujoco-adaptive/batch-broadphase-v1'


def sources():
    base=DATA/'decplm/mujoco-broadphase/fused-v1';ref=read_json(base/'reference.json');a=read_json(base/'audit.json')
    if not a.get('passed') or not closed(a['sources_sha256']) or not closed({r['file']:r['sha256'] for r in ref['cases']}):raise ValueError('Original complete broadphase proof required')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_batch_broadphase_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_broadphase_reader.cpp',ROOT/'tt_isaac/mujoco_batch_kinematics_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_kinematics_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_precision_kinematics.hpp',fk_directory()/'contract.json',fk_directory()/'metadata.npz',base/'reference.json',base/'audit.json',base/'metadata.npz']
    return {**a['sources_sha256'],**{str(p):digest(p) for p in paths}}


def native():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve native batch broadphase')
    hashes=sources();base=DATA/'decplm/mujoco-broadphase/fused-v1';ref=read_json(base/'reference.json');fc=read_json(fk_directory()/'contract.json')
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],batch_sizes=[4,16],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=None;trace=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch_broadphase_runtime import DeviceBatchBroadphase
            from .mujoco_batch_kinematics_runtime import DeviceBatchKinematics
            from .decplm_replay_probe import BroadphaseOracle
            if not TRACE_ALLOC_TRACKING:raise ValueError('Allocation tracker required')
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=64*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            oracle=BroadphaseOracle(DATA/'decplm')
            def geometry(i):
                with np.load(ref['cases'][i]['file']) as a:return [a[k].copy() for k in (('geom_xpos','geom_xmat') if 'geom_xpos' in a else ('position','rotation'))]
            def upload(a,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(a.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                with np.load(base/'metadata.npz') as a:runtime=DeviceBatchBroadphase(device,utils,a,b)
                initial=[np.stack(v) for v in zip(*[geometry(i) for i in range(b)])];slots=[upload(v) for v in initial]
                with device_only(utils):
                    runtime(*slots);ttnn.synchronize_device(device);trace=ttnn.begin_trace_capture(device,cq_id=0)
                    try:runtime(*slots)
                    finally:ttnn.end_trace_capture(device,trace,cq_id=0)
                def save(kind,index,values,ids,invalid=None,qpos=None):
                    actual=[ttnn.to_torch(v).numpy().copy() for v in (runtime.pairs,runtime.groups,runtime.status)]
                    file=f'b{b}-{kind}-{index}.npz';extra={} if qpos is None else {'input_qpos':qpos}
                    np.savez_compressed(folder/file,position=values[0],rotation=values[1],pairs=actual[0],groups=actual[1],status=actual[2],**extra)
                    row=dict(batch_size=b,kind=kind,index=index,cases=ids,invalid_environment=invalid,file=file,output_sha256=digest(folder/file),passed=False);report['records'].append(row);write_json(path,report)
                    for e in range(b):
                        wanted=oracle.evaluate(values[0][e],values[1][e]) if e!=invalid else (np.ones(2402,np.uint32),np.ones(185,np.uint32))
                        for v,w in zip(actual[:2],wanted,strict=True):np.testing.assert_array_equal(v[e],w)
                        np.testing.assert_array_equal(actual[2][e],np.r_[int(e==invalid),np.zeros(7)].astype('uint32'))
                    row['passed']=True;report['state']='running';write_json(path,report)
                def replay(values):
                    for v,slot in zip(values,slots,strict=True):
                        host=ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT);ttnn.copy_host_to_device_tensor(host,slot)
                    with device_only(utils):ttnn.synchronize_device(device);ttnn.execute_trace(device,trace,cq_id=0,blocking=True)
                for start in range(0,430,b):
                    ids=[(start+e)%430 for e in range(b)];values=[np.stack(v) for v in zip(*[geometry(i) for i in ids])]
                    replay(values);save('fixture',start,values,ids)
                for index in range(6):
                    values=[v.copy() for v in initial];e=index%b
                    values[index//3][e].flat[-1]=(np.nan,np.inf,-np.inf)[index%3]
                    replay(values);save('invalid',index,values,list(range(b)),e)
                replay(initial);save('recovery',0,initial,list(range(b)))
                ttnn.release_trace(device,trace);trace=None
                private=upload(np.zeros((b,224),dtype='uint32'),ttnn.uint32)
                with np.load(fk_directory()/'metadata.npz') as a:fk=DeviceBatchKinematics(device,utils,a['real'],a['integer'],private)
                for start in range(0,145,b):
                    ids=[(start+e)%145 for e in range(b)];qpos=[]
                    for i in ids:
                        p=fk_directory()/fc['cases'][i]['file'];report['sources_sha256'][str(p)]=digest(p)
                        with np.load(p) as a:qpos.append(a['qpos'].copy())
                    qpos=np.stack(qpos);state=np.concatenate([qpos,np.zeros((b,55))],axis=1).astype('float64')
                    ttnn.copy(upload(state.view('uint32'),ttnn.uint32),private)
                    with device_only(utils):
                        out=fk();runtime(out[8],out[9])
                    ttnn.synchronize_device(device)
                    values=[ttnn.to_torch(out[i]).numpy().copy() for i in (8,9)]
                    save('kinematics',start,values,ids,qpos=qpos)
                print('BATCH_BROADPHASE_NATIVE',b,flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']),trace_replays=sum(r['kind']!='kinematics' for r in report['records']),trace_allocation_tracking=True,direct_kinematics_handoff=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if trace is not None:ttnn.release_trace(device,trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
