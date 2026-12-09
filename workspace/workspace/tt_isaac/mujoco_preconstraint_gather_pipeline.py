"""Tracked constraints consuming actual device-selected and gathered contacts."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    from .mujoco_preconstraint_gather_export import directory,checked_reference
    folder=directory();checked_reference();e=read_json(folder/'export.json',{})
    graph=folder/'constraints/codegen/graph_0';path=folder/'pipeline-native.json'
    if path.exists():raise FileExistsError('Preserve physical pipeline attempt')
    assert e.get('passed') and closed(e['sources_sha256']) and digest(graph/'main.py')==e['graph_sha256']
    schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    sources=[Path(__file__),folder/'export.json',folder/'gather-v2-audit.json',folder/'reference.json',graph/'main.py',DATA/'decplm/runtime/schema.json']
    sources += [ROOT/'tt_isaac'/name for name in ('mujoco_preconstraint_selector.py','mujoco_preconstraint_gather_runtime_v2.py','kernels/mujoco_preconstraint_gather_reader_v2.cpp','kernels/mujoco_preconstraint_select_reader.cpp','decplm_world.py','generated_runtime.py')]
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],trace_allocation_tracking=True,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,sources_sha256={str(p):digest(p) for p in sources})
    device=program=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .decplm_world import Program
            from .mujoco_preconstraint_selector import DeviceContactSelector
            from .mujoco_preconstraint_gather_runtime_v2 import DeviceSelectedContactInputs
            assert TRACE_ALLOC_TRACKING
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            with np.load(folder/'metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
            selector=DeviceContactSelector(device,utils,metadata['includemargin']);gather=DeviceSelectedContactInputs(device,utils,metadata);program=Program(graph,utils)
            def upload(a):
                a=np.asarray(a).copy();return ttnn.from_torch(torch.from_numpy(a),dtype=ttnn.int32 if a.dtype.kind in 'iu' else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            values=[]
            for i in range(33):
                input_path=full/f'case-{i}-constraint-inputs.npz';report['sources_sha256'][str(input_path)]=digest(input_path)
                with np.load(input_path) as a:values.append([upload(a[str(n)]) for n in [*e['global_input_leaves'],*[schema['names']['contact.'+k] for k in ('dist','pos','frame')]]])
            def arguments(v):
                selector.select(v[4]);contact=gather(*v[4:],selector.indices,selector.status)
                return [*v[:4],*contact,selector.count]
            with device_only(utils):
                for v in values:arguments(v)
                program.prepare_trace(arguments(values[0]),device);program.capture()
            for i,v in enumerate(values):
                with device_only(utils):out=program(arguments(v))
                status=ttnn.to_torch(gather.status).numpy().ravel().copy()
                mapping=ttnn.to_torch(selector.mapping).numpy().copy()
                assert status[0]==0
                actual={k:ttnn.to_torch(x).numpy().copy() for k,x in zip(('efc_J','efc_D','efc_aref'),out,strict=True)}
                np.savez_compressed(folder/f'pipeline-native-{i}.npz',**actual,status=status,mapping=mapping)
                expected_path=folder/f'case-{i}-reference.npz';report['sources_sha256'][str(expected_path)]=digest(expected_path)
                errors={}
                with np.load(expected_path) as a:
                    for k,x in actual.items():
                        np.testing.assert_allclose(x,a[k],rtol=1e-4,atol=1e-4);errors[k]=float(abs(x-a[k]).max())
                report['cases'].append(dict(case=i,passed=True,errors=errors));report['state']='running';write_json(path,report)
                print('CONTACT_GATHER_CONSTRAINT_PIPELINE',i,errors,flush=True)
            report.update(state='checked',passed=True,trace_replays=program.replays,outputs_sha256={p.name:digest(p) for p in folder.glob('pipeline-native-*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if program is not None and program.trace is not None:ttnn.release_trace(device,program.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
