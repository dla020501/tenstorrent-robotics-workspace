"""Physical compact constraint component proof with precomputed selection maps.

Maps are fixture inputs, not a live CPU physics fallback. Device-side selection
and full-world integration are explicitly not established by this proof.
"""
import fcntl
import os
from pathlib import Path
import sys
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_preconstraint_device import directory,checked_reference


def native():
    folder=directory();reference=checked_reference();e=read_json(folder/'export.json',{})
    graph=folder/'constraints/codegen/graph_0'
    if not e.get('passed') or not closed(e.get('sources_sha256')) or e.get('graph_sha256')!=digest(graph/'main.py'):
        raise ValueError('Current successful compact constraint export required')
    path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical component attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],native_verified=False,
        full_physics_integration_verified=False,speedup_verified=False,device_selection_verified=False,
        selection_source='precomputed fixture map; live device selector not implemented',
        sources_sha256={str(p):digest(p) for p in (Path(__file__),folder/'export.json',folder/'reference.json',graph/'main.py')},started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(path,report)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .decplm_world import Program
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole required')
            program=Program(graph,utils)
            def upload(x):
                a=np.asarray(x).copy()
                dtype=ttnn.int32 if a.dtype.kind in 'iu' else ttnn.float32
                return ttnn.from_torch(torch.from_numpy(a),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
            for case in reference['cases']:
                index=case['case']
                with np.load(full/f'case-{index}-constraint-inputs.npz') as a:values=[upload(a[str(i)]) for i in e['input_leaves']]
                with np.load(folder/f'case-{index}.npz') as a:
                    values.extend([upload(a['mapping']),upload(a['count'])])
                    expected={name:a[name].copy() for name in ('efc_J','efc_D','efc_aref')}
                with device_only(utils):out=program(values)
                actual={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(expected,out)}
                np.savez_compressed(folder/f'native-case-{index}.npz',**actual)
                errors={}
                for name,value in actual.items():
                    np.testing.assert_allclose(value,expected[name],rtol=1e-4,atol=1e-4)
                    errors[name]=float(abs(value-expected[name]).max())
                report['cases'].append(dict(case=index,passed=True,errors=errors))
                report['state']='running';write_json(path,report)
                print('PRECONSTRAINT_NATIVE',index,errors,flush=True)
            report.update(state='checked',passed=True,native_verified=True,
                outputs_sha256={p.name:digest(p) for p in folder.glob('native-case-*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
