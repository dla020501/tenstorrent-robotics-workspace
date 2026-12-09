"""Tracked batched Newton with bounded done-vector dispatch and frozen solved lanes."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    folder=DATA/'decplm/mujoco-adaptive/batch-newton-v1';path=folder/'native-v2.json'
    if path.exists():raise FileExistsError('Preserve batch Newton native attempt')
    r=read_json(folder/'reference.json');e=read_json(folder/'export.json');direction_audit=DATA/'decplm/mujoco-adaptive/batch-newton-direction-v1/audit.json';a=read_json(direction_audit)
    assert r['passed'] and e['passed'] and a['passed']
    sources={**r['sources_sha256'],**e['sources_sha256'],**a['sources_sha256'],**{str(folder/k):v for k,v in r['outputs_sha256'].items()}};assert closed(sources)
    for name in ('linear','search'):
        p=folder/name/'codegen/graph_0/main.py';assert digest(p)==e['graphs_sha256'][name];sources[str(p)]=digest(p)
    for p in (Path(__file__),folder/'reference.json',folder/'export.json',direction_audit,ROOT/'tt_isaac/mujoco_batch_newton_direction_runtime.py',ROOT/'tt_isaac/decplm_world.py',ROOT/'tt_isaac/generated_runtime.py'):sources[str(p)]=digest(p)
    report=dict(state='initializing',passed=False,pid=os.getpid(),batches=[],batch_size=4,trace_allocation_tracking=True,sources_sha256=sources,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .decplm_world import Program
            from .mujoco_batch_newton_direction_runtime import DeviceBatchNewtonDirection
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            linear=Program(folder/'linear/codegen/graph_0',utils);search=Program(folder/'search/codegen/graph_0',utils);direction=DeviceBatchNewtonDirection(device,utils,4)
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.uint32 if x.dtype==np.uint32 else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            all_inputs=[]
            for spec in r['batches']:
                with np.load(folder/f"batch-{spec['start']}.npz") as a:all_inputs.append([upload(a[str(k)]) for k in range(8)])
            zero=[upload(np.zeros(shape,np.uint32 if i==2 else np.float32)) for i,shape in enumerate(((4,228),(4,54),(4,),(4,),(4,)))]
            with device_only(utils):
                linear.prepare_trace([all_inputs[0][i] for i in (0,1,2,4,5,6,7)],device)
                step=direction(*linear.output_slots);search.prepare_trace([step,*all_inputs[0],*zero],device)
                linear.capture();search.capture()
            full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';active=DATA/'decplm/mujoco-adaptive/active-rows-v1';full_reference=read_json(full/'reference.json')
            for spec,initial in zip(r['batches'],all_inputs,strict=True):
                values=list(initial);previous=zero;history=[[] for _ in range(6)];done_history=[];counts=np.zeros(4,np.int32);old_done=np.zeros(4,np.uint32)
                for iteration in range(50):
                    with device_only(utils,allow_control_vector=4):
                        matrix,gradient=linear([values[i] for i in (0,1,2,4,5,6,7)]);step=direction(matrix,gradient)
                        out=search([step,*values,*previous]);values[0]=out[0];previous=list(out[1:])
                        done=np.asarray(utils.get_control_flags(out[3]),dtype=np.uint32)
                    actual=[ttnn.to_torch(v).numpy().copy() for v in out]
                    for env in range(4):
                        if old_done[env]:
                            for k in range(6):np.testing.assert_array_equal(actual[k][env],history[k][-1][env])
                        else:counts[env]+=1
                    for k in range(6):history[k].append(actual[k])
                    done_history.append(done);old_done=done
                    if done.all():break
                if not done.all():raise ValueError('Original 50-iteration limit exceeded')
                np.savez_compressed(folder/f"native-v2-{spec['start']}.npz",**{str(k):v for k,v in enumerate(actual)},**{'history_'+str(k):np.asarray(v) for k,v in enumerate(history)},iterations=counts,done_history=np.asarray(done_history))
                errors=[]
                for env,case in enumerate(spec['cases']):
                    with np.load(active/f'case-{case}-inputs.npz') as a:ids=a['ids'].copy()
                    force=np.zeros(37521,np.float32);rows=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()];force[rows]=actual[1][env,:len(rows)]
                    with np.load(full/f'case-{case}-newton-reference.npz') as a:
                        error=float(abs(actual[0][env]-a['0']).max());np.testing.assert_allclose(actual[0][env],a['0'],rtol=1e-4,atol=1e-2);np.testing.assert_allclose(force,a['1'],rtol=1e-4,atol=1e-2)
                    budget=full_reference['cases'][case]['max_c_qacc_error']
                    if budget is not None and (error+budget)*.005>=1e-3:raise ValueError(f'Case {case} original conservative C velocity budget exceeded')
                    errors.append(error)
                report['batches'].append(dict(start=spec['start'],cases=spec['cases'],passed=True,iterations=counts.tolist(),rounds=iteration+1,acceleration_errors=errors));report['state']='running';write_json(path,report)
                print('BATCH_NEWTON_NATIVE',spec['start'],counts.tolist(),errors,flush=True)
            report.update(state='checked',passed=True,linear_replays=linear.replays,search_replays=search.replays,outputs_sha256={p.name:digest(p) for p in folder.glob('native-v2-*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                for p in (locals().get('linear'),locals().get('search')):
                    if p is not None and p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
