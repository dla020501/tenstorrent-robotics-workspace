"""Device equivalence of retained force output across original parameterized inputs."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';base=DATA/'decplm';folder=base/'mujoco-adaptive/batch-force-only-v1';path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve force-only equivalence evidence')
    export=read_json(folder/'export.json');assert export['passed'] and closed(export['sources_sha256']) and closed(export['outputs_sha256']);selection=export['input_selection']
    sources={**export['sources_sha256'],**export['outputs_sha256'],str(folder/'export.json'):digest(folder/'export.json'),str(Path(__file__)):digest(__file__)};fixtures=[]
    for case in range(4):
        p=base/'parameterized-core'/f'fwd_acceleration-inputs-{case}.npz';sources[str(p)]=digest(p)
        with np.load(p) as a:fixtures.append([a[str(i)].copy() for i in range(9)])
    report=dict(passed=False,state='running',sources_sha256=sources,records=[],physics_verified=False,cpu_speedup_verified=False);device=None;programs=[]
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from .generated_runtime import device_only
            from .decplm_world import Program
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING
            torch.set_num_threads(1);sys.path.insert(0,str(base/'pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            values=[np.stack([v[i] for v in fixtures]) for i in range(9)]
            inputs=[tt.from_torch(torch.from_numpy(v),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for v in values]
            original=Program(base/'parameterized-core/batch4/fwd_acceleration/codegen/graph_0',utils);candidate=Program(folder/'codegen/graph_0',utils);programs=[original,candidate]
            with device_only(utils):original.prepare_trace(inputs,device);candidate.prepare_trace([inputs[i] for i in selection],device);original.capture();candidate.capture()
            for rotation in range(4):
                for i,tensor in enumerate(inputs):
                    value=np.stack([fixtures[(e+rotation)%4][i] for e in range(4)]);host=tt.from_torch(torch.from_numpy(value),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT);tt.copy_host_to_device_tensor(host,tensor)
                with device_only(utils):old=original(inputs);new=candidate([inputs[i] for i in selection])
                assert len(old)==2 and len(new)==1
                before=tt.to_torch(old[0]).numpy().copy();after=tt.to_torch(new[0]).numpy().copy();assert np.isfinite(after).all();np.testing.assert_array_equal(before.view(np.uint32),after.view(np.uint32))
                file=f'rotation-{rotation}.npz';np.savez_compressed(folder/file,original=before,candidate=after);report['records'].append(dict(rotation=rotation,cases=[(e+rotation)%4 for e in range(4)],file=file,sha256=digest(folder/file)));write_json(path,report)
            report.update(passed=True,state='checked',environments=16,distinct_inputs=4,bit_exact_force=True,trace_allocation_tracking=True,trace_replays=[p.replays for p in programs])
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:
                for p in programs:
                    if p.trace is not None:tt.release_trace(device,p.trace)
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':main()
