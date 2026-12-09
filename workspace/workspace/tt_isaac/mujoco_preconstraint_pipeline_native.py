"""Tracked device selection, constraint assembly, Newton and force restoration."""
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
    source=DATA/'decplm/mujoco-adaptive/preconstraint-v1'
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-pipeline-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical attempt')
    from .mujoco_preconstraint_device import checked_reference
    checked_reference();export=read_json(source/'export.json');audit=read_json(source/'audit.json')
    if not export.get('passed') or not closed(export['sources_sha256']) or not audit.get('passed') or not closed(audit['sources_sha256']):raise ValueError('Require current compact constraint proof')
    graph=source/'constraints/codegen/graph_0'
    if digest(graph/'main.py')!=export['graph_sha256']:raise ValueError('Graph changed')
    schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],boundary_cases=[],
        trace_allocation_tracking=True,device_selection_verified=False,full_physics_integration_verified=False,speedup_verified=False,
        sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_preconstraint_selector.py',ROOT/'tt_isaac/kernels/mujoco_preconstraint_select_reader.cpp',source/'reference.json',source/'export.json',source/'audit.json',graph/'main.py',ROOT/'tt_isaac/mujoco_preconstraint_material.py',ROOT/'tt_isaac/kernels/mujoco_preconstraint_material_reader.cpp',DATA/'decplm/mujoco-adaptive/active-rows-v1/newton/codegen/graph_0/main.py')},started_at=now())
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn,mujoco
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            if not TRACE_ALLOC_TRACKING:raise RuntimeError('Allocation tracking required')
            from .mujoco_preconstraint_selector import DeviceContactSelector
            from .mujoco_preconstraint_material import SelectedContactMaterial
            from .generated_runtime import device_only
            from .decplm_world import Program
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
            if any(np.any(x) for x in (m.geom_margin,m.geom_gap,m.pair_margin,m.pair_gap)):raise ValueError('Requires original zero-margin model')
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            selector=DeviceContactSelector(device,utils,np.zeros(12495,np.float32));program=Program(graph,utils)
            def upload(x):
                a=np.asarray(x).copy();return ttnn.from_torch(torch.from_numpy(a),dtype=ttnn.int32 if a.dtype.kind in 'iu' else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def read_selection(outputs):return [ttnn.to_torch(x).numpy().copy() for x in outputs]
            slot=export['input_leaves'].index(schema['names']['contact.dist'])
            all_inputs=[];distances=[];newton_inputs=[]
            for i in range(33):
                with np.load(full/f'case-{i}-constraint-inputs.npz') as a:
                    all_inputs.append([upload(a[str(n)]) for n in export['input_leaves']]);distances.append(a[str(schema['names']['contact.dist'])].copy())
                with np.load(full/f'case-{i}-newton-inputs.npz') as a:newton_inputs.append([upload(a[str(n)]) for n in range(5)])
            material=SelectedContactMaterial(device,utils,selector,newton_inputs[0][4])
            solver=Program(DATA/'decplm/mujoco-adaptive/active-rows-v1/newton/codegen/graph_0',utils)
            dummy=upload(np.zeros(228,np.float32))
            with device_only(utils):
                for values in all_inputs:
                    selector.select(values[slot]);material.gather();material.expand(dummy)
                selected=selector.select(all_inputs[0][slot])
                program.prepare_trace([*all_inputs[0],*selected[:2]],device)
                solver.prepare_trace([*newton_inputs[0][:4],material.gather(),*program.output_slots],device)
                program.capture();solver.capture()
            for i,(values,dist) in enumerate(zip(all_inputs,distances,strict=True)):
                with device_only(utils):selected=selector.select(values[slot])
                mapping,count,flag=read_selection(selected)
                ids=np.flatnonzero(dist<0);assert int(flag)==0 and int(count)==len(ids)
                np.testing.assert_array_equal(mapping[:len(ids)],ids)
                # Graph consumes actual device outputs, never reuploaded CPU maps.
                with device_only(utils):out=program([*values,*selected[:2]])
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('efc_J','efc_D','efc_aref'),out)}
                indices=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()];errors={}
                with np.load(full/f'case-{i}-constraint-reference.npz') as a:
                    for k,v in actual.items():
                        expected=np.zeros_like(v);expected[:len(indices)]=a[k][indices]
                        np.testing.assert_allclose(v,expected,rtol=1e-4,atol=1e-4);errors[k]=float(abs(v-expected).max())
                with device_only(utils):friction=material.gather()
                args=[*newton_inputs[i][:4],friction,*out]
                for iteration in range(50):
                    with device_only(utils,allow_control_scalars=True):
                        solved=solver(args);args[0]=solved[0];done=utils.get_scalar_from_tensor(solved[3])
                    if done:break
                if not done:raise ValueError('Original Newton iteration bound exceeded')
                with device_only(utils):expanded=material.expand(solved[1])
                acceleration=ttnn.to_torch(solved[0]).numpy().copy();force=ttnn.to_torch(expanded).numpy().copy()
                friction_actual=ttnn.to_torch(friction).numpy().copy()
                with np.load(full/f'case-{i}-newton-inputs.npz') as a:np.testing.assert_array_equal(friction_actual[:len(ids)],a['4'][ids])
                with np.load(full/f'case-{i}-newton-reference.npz') as a:
                    np.testing.assert_allclose(acceleration,a['0'],rtol=1e-4,atol=1e-2)
                    np.testing.assert_allclose(force,a['1'],rtol=1e-4,atol=1e-2)
                np.savez_compressed(folder/f'case-{i}.npz',**actual,mapping=mapping,count=count,flag=flag,dist=dist,acceleration=acceleration,force=force,friction=friction_actual)
                report['cases'].append(dict(case=i,passed=True,contacts=len(ids),errors=errors));write_json(path,report)
                print('SELECTED_NATIVE',i,len(ids),errors,flush=True)
            cases={}
            for n in (0,64,65):
                d=np.ones(12495,np.float32);d[:n]=-1;cases[f'capacity-{n}']=(d,n,int(n>64))
            d=np.ones(12495,np.float32);d[:4]=[0,-0.,np.nextafter(np.float32(0),np.float32(-1)),np.nextafter(np.float32(0),np.float32(1))];cases['subnormal-signed-zero']=(d,1,0)
            for value,name in ((np.nan,'nan'),(np.inf,'inf'),(-np.inf,'negative-inf')):
                d=np.ones(12495,np.float32);d[42]=value;cases[name]=(d,0,1)
            for name,(dist,n,fallback) in cases.items():
                tensor=upload(dist)
                with device_only(utils):result=selector.select(tensor)
                mapping,count,flag=read_selection(result)
                assert int(count)==n and int(flag)==fallback,(name,count,flag)
                ids=np.flatnonzero(np.isfinite(dist)&(dist<0))[:64]
                np.testing.assert_array_equal(mapping[:len(ids)],ids)
                np.savez_compressed(folder/f'boundary-{name}.npz',dist=dist,mapping=mapping,count=count,flag=flag)
                report['boundary_cases'].append(dict(name=name,passed=True,count=n,fallback=bool(fallback)))
            report.update(state='checked',passed=True,trace_replays=program.replays,solver_replays=solver.replays,device_selection_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if 'solver' in locals() and solver.trace is not None:ttnn.release_trace(device,solver.trace)
                if 'program' in locals() and program.trace is not None:ttnn.release_trace(device,program.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
