"""Measure actual solver matrix products; no relaxed full-physics claim."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'compensated-matmul-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve matrix product experiment')
    proof=read_json(root/'batch-newton-v1/audit.json');assert proof['passed'] and closed(proof['sources_sha256'])
    hashes={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_compensated_matmul.py',root/'batch-newton-v1/audit.json')};report=dict(passed=False,state='running',records=[],sources_sha256=hashes,physics_verified=False,cpu_speedup_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from .generated_runtime import device_only
            from .mujoco_compensated_matmul import plain,compensated
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            for start in range(0,33,4):
                p=root/'batch-newton-v1'/f'batch-{start}.npz';hashes[str(p)]=digest(p)
                with np.load(p) as a:v={k:a[k].copy() for k in a.files}
                products=[('mass_acc',v['1'],v['0'][...,None]),('jac_acc',v['5'],v['0'][...,None]),('reaction',v['5'].transpose(0,2,1).copy(),v['output_1'][...,None]),('weighted_gram',v['5'].transpose(0,2,1).copy(),v['5']*v['6'][...,None])]
                for name,left,right in products:
                    expected=left.astype('float64')@right.astype('float64');scale=np.abs(left.astype('float64'))@np.abs(right.astype('float64'))
                    tensors=[tt.from_torch(torch.from_numpy(x),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for x in (left,right)];outputs={};metrics={}
                    for label,fn in [('plain',plain),('compensated',compensated)]:
                        with device_only(utils):value=fn(*tensors)
                        output=tt.to_torch(value).numpy().copy();assert np.isfinite(output).all();outputs[label]=output
                        error=np.abs(output-expected);metrics[label]=dict(maximum_absolute_error=float(error.max()),maximum_scaled_error=float((error/np.maximum(scale,1e-30)).max()))
                        if start==0:
                            slot=tt.clone(value);del value
                            def run():tt.copy(fn(*tensors),slot)
                            with device_only(utils):run();run()
                            tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0)
                            try:
                                with device_only(utils):run()
                            finally:tt.end_trace_capture(device,trace,cq_id=0)
                            try:
                                tt.execute_trace(device,trace,cq_id=0,blocking=True);times=[]
                                for _ in range(3):
                                    begin=time.perf_counter_ns()
                                    for _ in range(20):tt.execute_trace(device,trace,cq_id=0,blocking=True)
                                    times.append((time.perf_counter_ns()-begin)*1e-9/20)
                                np.testing.assert_array_equal(tt.to_torch(slot).numpy(),output);metrics[label]['seconds_per_call']=times
                            finally:tt.release_trace(device,trace)
                            del slot
                        else:del value
                    file=f'{start}-{name}.npz';np.savez_compressed(folder/file,left=left,right=right,expected=expected,scale=scale,**outputs)
                    report['records'].append(dict(start=start,product=name,metrics=metrics,file=file,sha256=digest(folder/file)));write_json(path,report);print('MATMUL',start,name,metrics,flush=True)
            report.update(passed=True,state='checked',trace_allocation_tracking=True,scope='Actual saved solver matrix inputs, isolated products only; full solver and trajectory accuracy unverified')
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':main()
