"""Compare device reduction candidate against the existing FP32 sum tree."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,device_lock_path,write_json,now
from .decplm_parameter_world import digest


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    folder=DATA/'decplm/mujoco-adaptive/exact-sfpu-reduce-v2';folder.mkdir(parents=True,exist_ok=True);path=folder/'boundary.json'
    if path.exists():raise FileExistsError('Preserve reduction experiment')
    report=dict(passed=False,state='running',records=[],cpu_speedup_verified=False,physics_cpu_fallback=False,sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_exact_sfpu_reduce_runtime_v2.py',*[ROOT/'tt_isaac/kernels'/('mujoco_exact_sfpu_reduce_'+name+'.cpp') for name in ('reader','writer','compute_v2')])});device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from .generated_runtime import device_only
            from .mujoco_exact_sfpu_reduce_runtime_v2 import exact_reduce as pairwise_reduce
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            def old(value):
                rows,width=value.shape
                while width>1:
                    half=width//2
                    value=tt.add(tt.slice(value,[0,0],[rows,half],[1,1]),tt.slice(value,[0,half],[rows,width],[1,1]),dtype=tt.float32)
                    width=half
                return value
            rng=np.random.default_rng(20261018)
            for rows,width in [(r,w) for r in (1,31,32,33,64,65) for w in (32,64,128,256)]:
                data=(rng.standard_normal((rows,width))*np.exp2(rng.integers(-40,41,(rows,width)))).astype('float32')
                # Include severe cancellation and zeros without changing normal finite domain.
                data[0,:width//2]=data[0,width//2:]*-1
                expected=data.copy()
                while expected.shape[1]>1:
                    half=expected.shape[1]//2;expected=expected[:,:half]+expected[:,half:]
                tensor=tt.from_torch(torch.from_numpy(data),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
                timings={};actual={}
                for label,fn in [('original',old),('candidate',pairwise_reduce)]:
                    with device_only(utils):value=fn(tensor)
                    actual[label]=tt.to_torch(value).numpy().copy();np.testing.assert_array_equal(actual[label].view(np.uint32),expected.view(np.uint32))
                    slot=tt.clone(value);del value
                    def run():tt.copy(fn(tensor),slot)
                    with device_only(utils):run();run()
                    tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0)
                    try:
                        with device_only(utils):run()
                    finally:tt.end_trace_capture(device,trace,cq_id=0)
                    try:
                        tt.execute_trace(device,trace,cq_id=0,blocking=True)
                        elapsed=[]
                        for trial in range(3):
                            begin=time.perf_counter_ns()
                            for _ in range(20):tt.execute_trace(device,trace,cq_id=0,blocking=True)
                            elapsed.append((time.perf_counter_ns()-begin)*1e-9/20)
                        np.testing.assert_array_equal(tt.to_torch(slot).numpy().view(np.uint32),expected.view(np.uint32));timings[label]=elapsed
                    finally:tt.release_trace(device,trace)
                    del slot
                file=f'boundary-{rows}-{width}.npz';np.savez_compressed(folder/file,input=data,expected=expected,**actual)
                report['records'].append(dict(rows=rows,width=width,bit_exact=True,seconds_per_call=timings,file=file,sha256=digest(folder/file)));write_json(path,report);print('REDUCTION',rows,width,{k:float(np.median(v)) for k,v in timings.items()},flush=True)
            report.update(passed=True,state='checked',trace_allocation_tracking=True,scope='Synthetic finite normal FP32 inputs; original and candidate tracked device reduction only, not whole physics throughput')
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':main()
