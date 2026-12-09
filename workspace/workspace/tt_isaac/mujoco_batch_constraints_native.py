"""Device batch selector/gather feeding one four-environment constraint graph."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    from .mujoco_batch_constraints_export_v2 import directory,checked_reference
    folder=directory();r=checked_reference();e=read_json(folder/'export.json',{});graph=folder/'constraints/codegen/graph_0';path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batched constraint device attempt')
    assert e['passed'] and closed(e['sources_sha256']) and digest(graph/'main.py')==e['graph_sha256']
    batch_audit=DATA/'decplm/mujoco-adaptive/batch-contacts-v1/audit.json';a=read_json(batch_audit);assert a['passed'] and closed(a['sources_sha256'])
    sources={**r['sources_sha256'],**a['sources_sha256'],**{str(folder/k):v for k,v in r['outputs_sha256'].items()}}
    for p in (Path(__file__),folder/'export.json',folder/'reference.json',graph/'main.py',batch_audit,ROOT/'tt_isaac/decplm_world.py',ROOT/'tt_isaac/generated_runtime.py'):sources[str(p)]=digest(p)
    report=dict(state='initializing',passed=False,pid=os.getpid(),batch_size=4,batches=[],sources_sha256=sources,trace_allocation_tracking=True,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False)
    device=program=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .decplm_world import Program
            from .mujoco_batch_contacts_runtime import DeviceBatchContacts
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1)
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            with np.load(DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1/metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
            contacts=DeviceBatchContacts(device,utils,metadata,4);program=Program(graph,utils)
            schema=read_json(DATA/'decplm/runtime/schema.json');full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
            def upload(value):return ttnn.from_torch(torch.from_numpy(value.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            batches=[]
            for spec in r['batches']:
                with np.load(folder/f"batch-{spec['start']}-inputs.npz") as a:globals=[upload(a[str(i)]) for i in range(4)]
                dynamic=[]
                for case in spec['cases']:
                    with np.load(full/f'case-{case}-constraint-inputs.npz') as a:dynamic.append([a[str(schema['names']['contact.'+k])].copy() for k in ('dist','pos','frame')])
                batches.append([*globals,*[upload(np.stack([v[i] for v in dynamic])) for i in range(3)]])
            def arguments(values):return [*values[:4],*contacts(*values[4:]),contacts.count]
            with device_only(utils):
                for values in batches:arguments(values)
                program.prepare_trace(arguments(batches[0]),device);program.capture()
            for spec,values in zip(r['batches'],batches,strict=True):
                with device_only(utils):out=program(arguments(values))
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('efc_J','efc_D','efc_aref'),out,strict=True)}
                actual.update(mapping=ttnn.to_torch(contacts.mapping).numpy().copy(),status=ttnn.to_torch(contacts.status).numpy().copy(),selection_status=ttnn.to_torch(contacts.selection_status).numpy().copy())
                np.savez_compressed(folder/f"native-{spec['start']}.npz",**actual)
                assert not actual['status'][:,0].any();errors={}
                with np.load(folder/f"batch-{spec['start']}-reference.npz") as expected:
                    for k in ('efc_J','efc_D','efc_aref'):
                        np.testing.assert_allclose(actual[k],expected[k],rtol=1e-4,atol=1e-4);errors[k]=float(abs(actual[k]-expected[k]).max())
                report['batches'].append(dict(start=spec['start'],cases=spec['cases'],passed=True,errors=errors));report['state']='running';write_json(path,report)
                print('BATCH_CONSTRAINT_NATIVE',spec['start'],errors,flush=True)
            report.update(state='checked',passed=True,trace_replays=program.replays,outputs_sha256={p.name:digest(p) for p in folder.glob('native-*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if program is not None and program.trace is not None:ttnn.release_trace(device,program.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
