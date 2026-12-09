"""Mixed compact/full device dispatch, forced paths and genuine overflow counts."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-fallback-v1';path=folder/'native-v2.json'
    if path.exists():raise FileExistsError('Preserve mixed fallback attempt')
    r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256']) and closed({str(folder/k):v for k,v in r['outputs_sha256'].items()})
    sources={**r['sources_sha256'],**{str(folder/k):v for k,v in r['outputs_sha256'].items()}}
    for p in (root/'batch-contact-solver-v1/audit.json',root/'allrows-solver-device-v1/export.json',root/'allrows-solver-device-v1/native.json'):
        a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
    for name in ('constraints','newton'):
        p=root/'allrows-solver-device-v1'/name/'codegen/graph_0/main.py';assert digest(p)==read_json(root/'allrows-solver-device-v1/export.json')['graphs_sha256'][name];sources[str(p)]=digest(p)
    for p in (Path(__file__),ROOT/'tt_isaac/mujoco_batch_fallback_runtime_v2.py',folder/'reference.json'):sources[str(p)]=digest(p)
    report=dict(state='initializing',passed=False,pid=os.getpid(),scenarios=[],sources_sha256=sources,physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False);device=solver=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_fallback_runtime_v2 import MixedBatchSolver
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            with np.load(root/'preconstraint-gather-v1/metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
            solver=MixedBatchSolver(device,utils,metadata)
            full=root/'allrows-solver-v2';contract=read_json(full/'contract.json');schema=read_json(DATA/'decplm/runtime/schema.json')
            assert contract['input_leaves']==[schema['names'][k] for k in ('qpos','qvel','subtree_com','cdof','contact.dist','contact.pos','contact.frame')]
            inputs=[];core=[];expected=[]
            for case in range(4):
                for p in (full/f'case-{case}-constraint-inputs.npz',full/f'case-{case}-newton-inputs.npz',full/f'case-{case}-newton-reference.npz'):sources[str(p)]=digest(p)
                with np.load(full/f'case-{case}-constraint-inputs.npz') as a:inputs.append([a[str(i)].copy() for i in contract['input_leaves']])
                with np.load(full/f'case-{case}-newton-inputs.npz') as a:core.append([a[str(i)].copy() for i in range(4)])
                with np.load(full/f'case-{case}-newton-reference.npz') as a:expected.append([a[str(i)].copy() for i in range(3)])
            specs=[('normal',None,None),('forced-one',[0,1,0,0],None),('forced-two',[1,0,0,1],None),('forced-all',[1,1,1,1],None),('overflow-65',None,(1,65)),('overflow-80',None,(2,80))]
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            scenarios=[]
            for name,forced,overflow in specs:
                iv=[[v.copy() for v in row] for row in inputs];cv=[[v.copy() for v in row] for row in core];ev=[[v.copy() for v in row] for row in expected]
                wanted=[bool(x) for x in forced] if forced is not None else [False]*4
                if overflow is not None:
                    env,count=overflow
                    with np.load(folder/f'overflow-{count}.npz') as a:
                        iv[env]=[a['input_'+str(i)].copy() for i in range(7)];cv[env]=[a['core_'+str(i)].copy() for i in range(4)];ev[env]=[a['output_'+str(i)].copy() for i in range(3)]
                    wanted[env]=True
                arrays=[np.stack([v[i] for v in iv]) for i in range(7)];cores=[np.stack([v[i] for v in cv]) for i in range(4)]
                np.savez_compressed(folder/(name+'-v2-inputs.npz'),**{'input_'+str(i):v for i,v in enumerate(arrays)},**{'core_'+str(i):v for i,v in enumerate(cores)})
                scenarios.append((name,forced,wanted,[upload(v) for v in arrays],[upload(v) for v in cores],ev,overflow))
            with device_only(utils):
                solver.prepare(scenarios[0][3],scenarios[0][4]);solver.capture()
            for name,forced,wanted,values,cores,ev,overflow in scenarios:
                with device_only(utils,allow_control_vector=4,allow_control_scalars=True):out,mask,counts=solver.solve(values,cores,forced)
                actual=[ttnn.to_torch(v).numpy().copy() for v in out]
                np.savez_compressed(folder/(name+'-v2-outputs.npz'),**{str(i):v for i,v in enumerate(actual)},full_mask=np.asarray(mask,np.uint32),iterations=counts)
                assert list(mask)==wanted;errors=[]
                for env in range(4):
                    for i in range(3):np.testing.assert_allclose(actual[i][env],ev[env][i],rtol=1e-4,atol=1e-2)
                    errors.append(float(abs(actual[0][env]-ev[env][0]).max()))
                report['scenarios'].append(dict(name=name,passed=True,full_mask=list(map(bool,mask)),iterations=counts.tolist(),acceleration_errors=errors,synthetic_overflow=overflow));report['state']='running';write_json(path,report)
                print('BATCH_FALLBACK_NATIVE',name,list(mask),counts.tolist(),errors,flush=True)
            report.update(state='checked',passed=True,full_constraint_replays=solver.full_constraints.replays,full_newton_replays=solver.full_newton.replays,compact_constraint_replays=solver.compact.constraints.replays,outputs_sha256={p.name:digest(p) for p in folder.glob('*-v2-inputs.npz')}|{p.name:digest(p) for p in folder.glob('*-v2-outputs.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if solver is not None:
                    for p in solver.programs:
                        if p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
