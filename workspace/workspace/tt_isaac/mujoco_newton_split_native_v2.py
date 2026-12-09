"""Allocation-tracked Newton pipeline using the fused device direction solve."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    folder=DATA/'decplm/mujoco-adaptive/newton-split-v1';path=folder/'native-v2.json'
    if path.exists():raise FileExistsError('Preserve split Newton physical attempt')
    e=read_json(folder/'export.json',{});a=read_json(folder/'audit-direction.json',{})
    if not e.get('passed') or not closed(e['sources_sha256']) or not a.get('passed') or not closed(a['sources_sha256']):raise ValueError('Current direction proof and graph export required')
    if set(e['graphs_sha256'])!={'linear','search'} or not closed({str(folder/k/'codegen/graph_0/main.py'):v for k,v in e['graphs_sha256'].items()}):raise ValueError('Actual graphs changed')
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],trace_allocation_tracking=True,linear_input_indices=[0,1,2,4,5,6,7],
        physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,
        sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'export.json',folder/'reference.json',folder/'native-direction.json',folder/'audit-direction.json')})
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            if not TRACE_ALLOC_TRACKING:raise ValueError('Allocation tracking required')
            from .generated_runtime import device_only
            from .decplm_world import Program
            from .mujoco_newton_direction_runtime import DeviceNewtonDirection
            from .mujoco_active_rows_reference import checked
            checked();torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            direction=DeviceNewtonDirection(device,utils);linear=Program(folder/'linear/codegen/graph_0',utils);search=Program(folder/'search/codegen/graph_0',utils)
            all_inputs=[];all_ids=[];source=DATA/'decplm/mujoco-adaptive/active-rows-v1';full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
            for i in range(33):
                with np.load(source/f'case-{i}-inputs.npz') as a:
                    all_inputs.append([ttnn.from_torch(torch.from_numpy(a[str(n)].copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for n in range(8)])
                    all_ids.append(a['ids'].copy())
            with device_only(utils):
                linear.prepare_trace([all_inputs[0][n] for n in (0,1,2,4,5,6,7)],device)
                step=direction(*linear.output_slots)
                search.prepare_trace([step,*all_inputs[0]],device)
                linear.capture();search.capture()
            reference=read_json(full/'reference.json')
            for i,(initial,ids) in enumerate(zip(all_inputs,all_ids,strict=True)):
                inputs=list(initial)
                for iteration in range(50):
                    with device_only(utils,allow_control_scalars=True):
                        matrix,gradient=linear([inputs[n] for n in (0,1,2,4,5,6,7)]);step=direction(matrix,gradient)
                        out=search([step,*inputs]);inputs[0]=out[0];done=utils.get_scalar_from_tensor(out[3])
                    if done:break
                if not done:raise ValueError('Split native Newton exceeded original50iterations')
                actual={str(k):ttnn.to_torch(value).numpy().copy() for k,value in enumerate(out)}
                rows=np.r_[np.arange(36),36+(3*ids[:,None]+np.arange(3)).ravel()]
                force=np.zeros(37521,np.float32);force[rows]=actual['1'][:len(rows)]
                for name,value in [('matrix',matrix),('gradient',gradient),('direction',step)]:actual[name]=ttnn.to_torch(value).numpy().copy()
                actual['raw_direction']=ttnn.to_torch(direction.raw).numpy().copy().view(np.float64).ravel()
                actual['expanded_force']=force
                np.savez_compressed(folder/f'native-v2-{i}.npz',**actual)
                with np.load(full/f'case-{i}-newton-reference.npz') as a:
                    error=float(abs(actual['0']-a['0']).max());np.testing.assert_allclose(actual['0'],a['0'],rtol=1e-4,atol=1e-2)
                    np.testing.assert_allclose(force,a['1'],rtol=1e-4,atol=1e-2)
                c_error=reference['cases'][i]['max_c_qacc_error']
                if c_error is not None and (error+c_error)*.005>=1e-3:raise ValueError('Original C velocity budget exceeded')
                report['cases'].append(dict(case=i,passed=True,iterations=iteration+1,acceleration_error=error));write_json(path,report)
                print('SPLIT_NATIVE',i,iteration+1,error,flush=True)
            report.update(state='checked',passed=True,native_verified=True,linear_replays=linear.replays,search_replays=search.replays,
                outputs_sha256={p.name:digest(p) for p in folder.glob('native-v2-*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                for program in [locals().get('linear'),locals().get('search')]:
                    if program is not None and program.trace is not None:ttnn.release_trace(device,program.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
