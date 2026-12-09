"""Physical selector plus compact constraint assembly, including fallback cases."""
import fcntl
import os
from pathlib import Path
import sys
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    source=DATA/'decplm/mujoco-adaptive/preconstraint-v1'
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-selected-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical attempt')
    from .mujoco_preconstraint_device import checked_reference
    checked_reference();export=read_json(source/'export.json');audit=read_json(source/'audit.json')
    if not export.get('passed') or not closed(export['sources_sha256']) or not audit.get('passed') or not closed(audit['sources_sha256']):raise ValueError('Require current compact constraint proof')
    graph=source/'constraints/codegen/graph_0'
    if digest(graph/'main.py')!=export['graph_sha256']:raise ValueError('Graph changed')
    schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],boundary_cases=[],
        device_selection_verified=False,full_physics_integration_verified=False,speedup_verified=False,
        sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_preconstraint_selector.py',ROOT/'tt_isaac/kernels/mujoco_preconstraint_select_reader.cpp',source/'reference.json',source/'export.json',source/'audit.json',graph/'main.py')},started_at=now())
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn,mujoco
            from .mujoco_preconstraint_selector import DeviceContactSelector
            from .generated_runtime import device_only
            from .decplm_world import Program
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
            if any(np.any(x) for x in (m.geom_margin,m.geom_gap,m.pair_margin,m.pair_gap)):raise ValueError('Requires original zero-margin model')
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            selector=DeviceContactSelector(device,utils,np.zeros(12495,np.float32));program=Program(graph,utils)
            def upload(x):
                a=np.asarray(x).copy();return ttnn.from_torch(torch.from_numpy(a),dtype=ttnn.int32 if a.dtype.kind in 'iu' else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def read_selection(outputs):return [ttnn.to_torch(x).numpy().copy() for x in outputs]
            slot=export['input_leaves'].index(schema['names']['contact.dist'])
            for i in range(33):
                with np.load(full/f'case-{i}-constraint-inputs.npz') as a:values=[upload(a[str(n)]) for n in export['input_leaves']];dist=a[str(schema['names']['contact.dist'])].copy()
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
                np.savez_compressed(folder/f'case-{i}.npz',**actual,mapping=mapping,count=count,flag=flag,dist=dist)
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
            report.update(state='checked',passed=True,device_selection_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
