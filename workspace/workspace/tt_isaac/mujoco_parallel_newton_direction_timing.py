"""Tracked trace replay timing for unchanged FP64 Newton directions."""
import fcntl,os,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    folder=DATA/'decplm/mujoco-adaptive/parallel-newton-direction-v1';path=folder/'timing.json'
    if path.exists():raise FileExistsError('Preserve timing')
    p=folder/'audit.json';a=read_json(p);assert a['passed'] and a['bit_exact_previous'] and closed(a['sources_sha256'])
    sources={**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)};report=dict(passed=False,state='running',sources_sha256=sources,records=[]);device=None;os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from types import SimpleNamespace
            from .generated_runtime import device_only
            from .mujoco_batch_newton_direction_runtime import DeviceBatchNewtonDirection as Old
            from .mujoco_parallel_newton_direction_runtime import DeviceBatchNewtonDirection as New
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1)
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=64*1024*1024);utils=SimpleNamespace(execute_cpu_hoisted_function=lambda xs,f:f(*xs))
            for b in (4,16):
                for start in (0,80):
                    with np.load(folder/f'batch-{b}-{start}.npz') as z:arrays=[z[k].copy() for k in ('matrix','gradient')];expected=z['raw'].copy()
                    inputs=[ttnn.from_torch(torch.from_numpy(x),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for x in arrays];times={}
                    for name,cls in [('original',Old),('parallel',New)]:
                        solver=cls(device,utils,b)
                        with device_only(utils):
                            solver(*inputs);trace=ttnn.begin_trace_capture(device,cq_id=0)
                            try:solver(*inputs)
                            finally:ttnn.end_trace_capture(device,trace,cq_id=0)
                            times[name]=[]
                            for _ in range(3):
                                ttnn.synchronize_device(device);begin=time.perf_counter_ns()
                                for _ in range(30):ttnn.execute_trace(device,trace,cq_id=0,blocking=True)
                                times[name].append((time.perf_counter_ns()-begin)*1e-9/30)
                            ttnn.release_trace(device,trace)
                        raw=ttnn.to_torch(solver.raw).numpy().copy().view('float64');assert raw.tobytes()==expected.tobytes()
                    report['records'].append(dict(batch_size=b,start=start,bit_exact=True,replays=90,seconds_per_call=times));print('PARALLEL_DIRECTION_TIMING',b,start,{k:float(np.median(v)) for k,v in times.items()},flush=True)
            report.update(passed=True,state='checked',trace_allocation_tracking=True)
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
