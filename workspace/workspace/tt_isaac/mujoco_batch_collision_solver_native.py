"""Actual device FK/collision/constraint/solver bridge on 18 original states."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():return DATA/'decplm/mujoco-adaptive/batch-collision-solver-v1'


def native():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve full collision/solver bridge attempt')
    hashes={}
    for name in ('batch-collision-v1','batch-fallback-v1','batch-kinematics-v1'):
        p=root/name/'audit.json';a=read_json(p)
        if not a.get('passed') or not closed(a['sources_sha256']):raise ValueError('Current component evidence required')
        hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
    for p in (Path(__file__),ROOT/'tt_isaac/mujoco_batch_collision_solver_runtime.py'):hashes[str(p)]=digest(p)
    full=root/'allrows-solver-v2';contract=read_json(full/'contract.json');reference=read_json(full/'reference.json')
    if [r['case'] for r in reference['cases'] if r['max_c_qacc_error'] is not None]!=list(range(18)):raise ValueError('All 18 physical-state cases required')
    hashes[str(full/'reference.json')]=digest(full/'reference.json')
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,scenarios=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=runtime=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch_collision_solver_runtime import BatchCollisionSolver
            if not TRACE_ALLOC_TRACKING:raise ValueError('Trace allocator tracking required')
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            runtime=BatchCollisionSolver(device,utils)
            def upload(v,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            batches=[];specs=[]
            for start in range(0,18,4):
                ids=[(start+e)%18 for e in range(4)];iv=[];cv=[]
                for case in ids:
                    for suffix in ('constraint-inputs','newton-inputs','newton-reference'):
                        p=full/f'case-{case}-{suffix}.npz';hashes[str(p)]=digest(p)
                    with np.load(full/f'case-{case}-constraint-inputs.npz') as a:iv.append([a[str(i)].copy() for i in contract['input_leaves'][:4]])
                    with np.load(full/f'case-{case}-newton-inputs.npz') as a:cv.append([a[str(i)].copy() for i in range(4)])
                values=[np.stack([v[i] for v in iv]) for i in range(4)];core=[np.stack([v[i] for v in cv]) for i in range(4)];state=np.concatenate([values[0].astype('float64'),values[1].astype('float64'),np.zeros((4,1))],axis=1)
                batches.append((upload(state.view('uint32'),ttnn.uint32),[upload(v) for v in values],[upload(v) for v in core]));specs.append((f'normal-{start}',ids,len(batches)-1,None))
            specs.extend([('forced-one',[0,1,2,3],0,[0,1,0,0]),('forced-all',[0,1,2,3],0,[1,1,1,1])])
            with device_only(utils,allow_control_vector=740,allow_control_scalars=True):runtime.prepare(batches)
            for name,ids,index,forced in specs:
                state,values,core=batches[index]
                with device_only(utils,allow_control_vector=740,allow_control_scalars=True):out,mask,iterations=runtime(state,values,core,forced)
                actual={str(i):ttnn.to_torch(v).numpy().copy() for i,v in enumerate(out)}
                actual.update({'input_'+str(i):ttnn.to_torch(v).numpy().copy() for i,v in enumerate(runtime.values)})
                actual.update({'core_'+str(i):ttnn.to_torch(v).numpy().copy() for i,v in enumerate(core)})
                actual.update(position=ttnn.to_torch(runtime.kinematics.outputs[8]).numpy().copy(),rotation=ttnn.to_torch(runtime.kinematics.outputs[9]).numpy().copy(),groups=np.array(runtime.flags,dtype='uint32').reshape(4,185),iterations=iterations,full_mask=np.array(mask,dtype='uint32'))
                file=name+'.npz';np.savez_compressed(folder/file,**actual)
                row=dict(name=name,cases=ids,force_full=forced,file=file,output_sha256=digest(folder/file),full_mask=list(map(bool,mask)),iterations=iterations.tolist(),passed=False);report['scenarios'].append(row);write_json(path,report)
                errors=[]
                for e,case in enumerate(ids):
                    with np.load(full/f'case-{case}-newton-reference.npz') as a:error=float(abs(actual['0'][e]-a['0']).max())
                    if (error+reference['cases'][case]['max_c_qacc_error'])*.005>=1e-3:raise ValueError('Original conservative C velocity budget exceeded: '+str((case,error)))
                    errors.append(error)
                for i in range(6):
                    if not np.isfinite(actual[str(i)]).all():raise ValueError('Nonfinite solver output')
                np.testing.assert_array_equal(actual['3'],1)
                row.update(passed=True,acceleration_errors=errors);report['state']='running';write_json(path,report);print('BATCH_COLLISION_SOLVER_NATIVE',name,errors,flush=True)
            report.update(state='checked',passed=True,environments=28,distinct_original_states=18,trace_allocation_tracking=True,compact_replays=runtime.solver.compact.constraints.replays,full_replays=runtime.solver.full_constraints.replays)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if runtime is not None:
                    for p in runtime.programs:
                        if p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
