"""Bit-exact reset/pack, all slots and tile-independent row padding boundaries."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import DATA,ROOT,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def main():
    folder=DATA/'decplm/mujoco-adaptive/collision-parallel-v4';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve experiment')
    names=['mujoco_batch_collision_parallel_v4.py','mujoco_batch_collision_runtime_v2.py','kernels/mujoco_batch_collision_parallel_reset_reader_v3.cpp','kernels/mujoco_batch_collision_parallel_pack_reader_v2.cpp','kernels/mujoco_batch_collision_reset_reader.cpp','kernels/mujoco_batch_collision_pack_reader.cpp']
    sources={str(ROOT/'tt_isaac'/n):digest(ROOT/'tt_isaac'/n) for n in names};sources[str(Path(__file__))]=digest(__file__)
    report=dict(passed=False,state='running',sources_sha256=sources,records=[]);device=None;os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_collision_parallel_v4 import BatchCollision as New
            from .mujoco_batch_collision_runtime_v2 import BatchCollision as Old
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=64*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            def upload(a,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(a.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            grid=device.compute_with_storage_grid_size();rng=np.random.default_rng(20261018)
            for b in (1,4,16):
                raw=[rng.normal(size=(b*12495,w)).astype('float32') for w in (8,8,16)];runtimes=[];tensors=[]
                for cls in (Old,New):
                    r=cls.__new__(cls);r.tt=ttnn;r.device=device;r.b=b;r.cores=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)];runtimes.append(r)
                    values=[upload(v) for v in raw];status=upload(np.zeros((b,8),dtype='uint32'),ttnn.uint32)
                    out=[upload(np.zeros(shape,dtype='float32')) for shape in ((b,12495),(b,12495,3),(b,12495,3,3))];tensors.append((values,status,out))
                record=dict(batch_size=b,lanes=min(32,grid.x*grid.y//b));saved={}
                for operation in ('pack','reset'):
                    results=[];timings=[]
                    for r,(values,status,out) in zip(runtimes,tensors,strict=True):
                        inputs=[*values,*out] if operation=='pack' else [*values,status]
                        name='mujoco_batch_collision_'+operation+'_reader.cpp';size=65536 if operation=='pack' else 4096
                        with device_only(utils):r.launch(name,inputs,[],size)
                        read=out if operation=='pack' else [*values,status]
                        results.append([ttnn.to_torch(v).numpy().copy() for v in read])
                        with device_only(utils):
                            trace=ttnn.begin_trace_capture(device,cq_id=0)
                            try:r.launch(name,inputs,[],size)
                            finally:ttnn.end_trace_capture(device,trace,cq_id=0)
                            samples=[]
                            for _ in range(3):
                                ttnn.synchronize_device(device);start=time.perf_counter_ns()
                                for _ in range(20):ttnn.execute_trace(device,trace,cq_id=0,blocking=True)
                                samples.append((time.perf_counter_ns()-start)*1e-9/20)
                            ttnn.release_trace(device,trace)
                        timings.append(samples)
                    for i,(a,z) in enumerate(zip(*results,strict=True)):
                        assert a.shape==z.shape and a.dtype==z.dtype and a.tobytes()==z.tobytes()
                        saved[f'{operation}_{i}']=z
                    if operation=='pack':
                        for v,expected in zip(results[1],(raw[0][:,0].reshape(b,12495),raw[1][:,:3].reshape(b,12495,3),raw[2][:,:9].reshape(b,12495,3,3)),strict=True):assert v.tobytes()==expected.tobytes()
                    else:
                        for i,v in enumerate(results[1]):
                            expected=np.zeros_like(v)
                            if i==0:expected[:,0]=1
                            if i==2:expected[:,[0,4,8]]=1
                            assert v.tobytes()==expected.tobytes()
                    record[operation]=dict(bit_exact=True,original_seconds=timings[0],parallel_seconds=timings[1])
                file=f'b{b}.npz';np.savez_compressed(folder/file,**saved);record.update(file=file,sha256=digest(folder/file));report['records'].append(record)
                print('COLLISION_PARALLEL_PASS',b,record['lanes'],flush=True)
            report.update(passed=True,state='checked',trace_allocation_tracking=True)
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
