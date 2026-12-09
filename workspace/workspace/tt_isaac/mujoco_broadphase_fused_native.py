"""Tracked chip replay of every fused broadphase fixture, plus invalid inputs."""
import fcntl
import os
from pathlib import Path
import sys
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    folder=DATA/'decplm/mujoco-broadphase/fused-v1';path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve fused broadphase device attempt')
    ref=read_json(folder/'reference.json',{})
    if (not ref.get('passed') or len(ref.get('cases',[]))!=430 or not closed(ref.get('sources_sha256'))
        or digest(folder/'metadata.npz')!=ref.get('metadata_sha256')
        or not closed({c['file']:c['sha256'] for c in ref['cases']})):raise ValueError('Current complete CPU reference required')
    sources={**ref['sources_sha256'],**{str(p):digest(p) for p in (Path(__file__),folder/'reference.json',folder/'metadata.npz',ROOT/'tt_isaac/mujoco_broadphase_fused_runtime.py',ROOT/'tt_isaac/kernels/mujoco_broadphase_fused_reader.cpp')}}
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],boundaries=[],sources_sha256=sources,
        physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,trace_allocation_tracking=True)
    device=None;trace=None;outputs={}
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(path,report)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_broadphase_fused_runtime import DeviceBroadphase
            from .decplm_replay_probe import BroadphaseOracle
            if not TRACE_ALLOC_TRACKING:raise ValueError('Trace allocation tracker required')
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=64*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            with np.load(folder/'metadata.npz') as a:runtime=DeviceBroadphase(device,utils,a)
            oracle=BroadphaseOracle(DATA/'decplm')
            def geometry(spec):
                with np.load(spec['file']) as a:
                    return [a[k].copy() for k in (('geom_xpos','geom_xmat') if 'geom_xpos' in a else ('position','rotation'))]
            initial=geometry(ref['cases'][0])
            slots=[ttnn.from_torch(torch.from_numpy(v),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for v in initial]
            with device_only(utils):
                runtime(*slots);ttnn.synchronize_device(device)
                trace=ttnn.begin_trace_capture(device,cq_id=0)
                try:runtime(*slots)
                finally:ttnn.end_trace_capture(device,trace,cq_id=0)
            def replay(values):
                for value,slot in zip(values,slots,strict=True):
                    host=ttnn.from_torch(torch.from_numpy(value),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.copy_host_to_device_tensor(host,slot)
                with device_only(utils):
                    ttnn.synchronize_device(device);ttnn.execute_trace(device,trace,cq_id=0,blocking=True)
                return [ttnn.to_torch(v).numpy().ravel().copy() for v in (runtime.pairs,runtime.groups,runtime.status)]
            for i,spec in enumerate(ref['cases']):
                values=geometry(spec);actual=replay(values)
                outputs[str(i)+'_pairs'],outputs[str(i)+'_groups'],outputs[str(i)+'_status']=actual
                np.testing.assert_array_equal(actual[2],np.zeros(8,np.uint32))
                for value,expected in zip(actual[:2],oracle.evaluate(*values),strict=True):np.testing.assert_array_equal(value,expected)
                report['cases'].append(dict(case=i,passed=True))
                if i%32==0:
                    report['state']='running';write_json(path,report);print('FUSED_BROADPHASE_NATIVE',i,flush=True)
            for i,value in enumerate((np.nan,np.inf,-np.inf)):
                values=[v.copy() for v in initial];values[0][117,2]=value;actual=replay(values)
                np.testing.assert_array_equal(actual[2],np.r_[1,np.zeros(7)].astype(np.uint32))
                np.testing.assert_array_equal(actual[0],1);np.testing.assert_array_equal(actual[1],1)
                for name,result in zip(('pairs','groups','status'),actual,strict=True):outputs[f'boundary_{i}_{name}']=result
                report['boundaries'].append(dict(kind=str(value),passed=True))
            # Invalid inputs must not poison a later finite replay using the same slots.
            actual=replay(initial)
            np.testing.assert_array_equal(actual[2],0)
            for value,expected in zip(actual[:2],oracle.evaluate(*initial),strict=True):np.testing.assert_array_equal(value,expected)
            for name,result in zip(('pairs','groups','status'),actual,strict=True):outputs['recovery_'+name]=result
            np.savez_compressed(folder/'native-outputs.npz',**outputs)
            report.update(state='checked',passed=True,trace_replays=434,invalid_input_recovery_verified=True,
                outputs_sha256={'native-outputs.npz':digest(folder/'native-outputs.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if trace is not None:ttnn.release_trace(device,trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':native()
