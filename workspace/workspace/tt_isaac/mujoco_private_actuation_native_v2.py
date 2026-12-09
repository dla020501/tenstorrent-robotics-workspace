"""Tracked device private-state actuation against original C at 64 trajectory inputs."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/private-actuation-v1';path=folder/'native-v2.json';r=read_json(folder/'reference.json')
    if path.exists():raise FileExistsError('Preserve private actuation native')
    assert r['passed'] and closed(r['sources_sha256']);sources={**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json'),str(Path(__file__)):digest(__file__)}
    for name in ('mujoco_private_actuation_runtime.py','kernels/mujoco_private_actuation_reader.cpp'):
        p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
    fixtures=[]
    for row in r['records']:
        with np.load(folder/row['file']) as z:fixtures.append({k:z[k].copy() for k in z.files})
    with np.load(folder/'metadata.npz') as z:meta={k:z[k].copy() for k in z.files}
    report=dict(passed=False,state='running',sources_sha256=sources,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False);device=None;trace=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_private_actuation_runtime import DevicePrivateActuation
            from .mujoco_batch_world_trace_v2 import StagedOutputs
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            def upload(x,dtype=tt.float32):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                private=upload(fixtures[0]['state'][:b].view('uint32'),tt.uint32);ctrl=upload(fixtures[0]['ctrl'][:b]);kernel=DevicePrivateActuation(device,utils,private,**meta);runtime=StagedOutputs(kernel,[upload(np.zeros((b,n),np.float32)) for n in (36,54)],tt)
                for target in (private,ctrl):
                    temporary=tt.clone(target);tt.copy(temporary,target);del temporary
                with device_only(utils):
                    runtime(ctrl);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);runtime(ctrl);tt.end_trace_capture(device,trace,cq_id=0)
                results=[]
                for step,v in enumerate(fixtures):
                    for values,target,dtype in ((v['state'][:b].view('uint32'),private,tt.uint32),(v['ctrl'][:b],ctrl,tt.float32)):
                        temporary=upload(values,dtype);tt.copy(temporary,target);del temporary
                    with device_only(utils):tt.synchronize_device(device);tt.execute_trace(device,trace,cq_id=0,blocking=True)
                    actual=[tt.to_torch(x).numpy().copy() for x in runtime.slots]
                    for x,name in zip(actual,('force','generalized'),strict=True):assert x.tobytes()==v[name][:b].astype('float32').tobytes(),(b,step,name,float(abs(x-v[name][:b]).max()))
                    np.testing.assert_array_equal(tt.to_torch(private).numpy().view('float64'),v['state'][:b]);results.append(actual)
                p=folder/f'native-{b}.npz';np.savez_compressed(p,force=np.stack([x[0] for x in results]),generalized=np.stack([x[1] for x in results]));sources[str(p)]=digest(p)
                report['records'].append(dict(batch_size=b,steps=64,environments=b*64,replays=64,bit_exact_c_float32=True,private_state_unchanged=True));tt.release_trace(device,trace);trace=None;print('PRIVATE_ACTUATION_NATIVE_PASS',b,flush=True)
            report.update(passed=True,state='checked',environments=1280,independent_original_c_verified=True)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if trace is not None:tt.release_trace(device,trace)
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
