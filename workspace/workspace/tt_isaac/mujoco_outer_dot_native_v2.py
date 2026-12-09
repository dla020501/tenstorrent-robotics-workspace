"""Exact-product rounding and exact-order reduction, before physics integration."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    folder=DATA/'decplm/mujoco-adaptive/outer-dot-v2';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve experiment')
    p=folder.parent/'exact-sfpu-reduce-v2/audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256'])
    sources={**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
    for name in ('mujoco_outer_dot_runtime_v2.py','kernels/mujoco_outer_dot_reader_v2.cpp','kernels/mujoco_outer_dot_compute_v2.cpp','kernels/mujoco_exact_sfpu_reduce_writer.cpp'):p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
    report=dict(state='running',passed=False,sources_sha256=sources,records=[]);device=None;os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from .generated_runtime import device_only
            from .mujoco_outer_dot_runtime_v2 import outer_dot
            from .mujoco_exact_sfpu_reduce_runtime_v2 import exact_reduce
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            rng=np.random.default_rng(20261019)
            shapes=[(1,1,1,32),(1,3,5,31),(4,228,1,54),(4,54,1,54),(4,54,1,228),(4,54,54,228),(4,54,54,192),(1,32,33,256)]
            for b,m,n,k in shapes:
                left=(rng.standard_normal((b,m,k))*np.exp2(rng.integers(-8,9,(b,m,k)))).astype('float32');right=(rng.standard_normal((b,n,k))*np.exp2(rng.integers(-8,9,(b,n,k)))).astype('float32')
                rows=b*m*n;width=max(32,1<<(k-1).bit_length());expected=np.pad((left[:,:,None,:]*right[:,None,:,:]).reshape(rows,k),((0,0),(0,width-k)))
                while expected.shape[1]>1:half=expected.shape[1]//2;expected=expected[:,:half]+expected[:,half:]
                tensors=[tt.from_torch(torch.from_numpy(v),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in (left,right)]
                def old():
                    product=tt.multiply(tt.reshape(tensors[0],(b,m,1,k)),tt.reshape(tensors[1],(b,1,n,k)),dtype=tt.float32)
                    value=tt.reshape(product,(rows,k))
                    if width!=k:value=tt.pad(value,[(0,0),(0,width-k)],0.)
                    return exact_reduce(value)
                actual={};timings={}
                for label,fn in [('original',old),('candidate',lambda:outer_dot(*tensors))]:
                    with device_only(utils):value=fn()
                    actual[label]=tt.to_torch(value).numpy().copy()
                    file=f'b{b}-m{m}-n{n}-k{k}.npz';np.savez_compressed(folder/file,left=left,right=right,expected=expected,**actual)
                    assert actual[label].shape==expected.shape and actual[label].tobytes()==expected.tobytes(),(label,b,m,n,k,float(abs(actual[label]-expected).max()))
                    slot=tt.clone(value);del value
                    def run():tt.copy(fn(),slot)
                    with device_only(utils):run();run()
                    tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0)
                    try:
                        with device_only(utils):run()
                    finally:tt.end_trace_capture(device,trace,cq_id=0)
                    try:
                        elapsed=[]
                        with device_only(utils):
                            for _ in range(3):
                                tt.synchronize_device(device);start=time.perf_counter_ns()
                                for _ in range(20):tt.execute_trace(device,trace,cq_id=0,blocking=True)
                                elapsed.append((time.perf_counter_ns()-start)*1e-9/20)
                        assert tt.to_torch(slot).numpy().tobytes()==expected.tobytes();timings[label]=elapsed
                    finally:tt.release_trace(device,trace)
                    del slot
                report['records'].append(dict(batch=b,m=m,n=n,k=k,bit_exact=True,file=file,sha256=digest(folder/file),seconds_per_call=timings));write_json(path,report);print('OUTER_DOT',b,m,n,k,{s:float(np.median(v)) for s,v in timings.items()},flush=True)
            report.update(passed=True,state='checked',trace_allocation_tracking=True,physics_integrated=False,cpu_speedup_verified=False)
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:
                import ttnn as tt
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
