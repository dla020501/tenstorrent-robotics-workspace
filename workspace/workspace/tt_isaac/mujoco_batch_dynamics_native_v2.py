"""Physical original articulated dynamics from distinct private states and controls."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_dynamics_reference import directory,FIELDS


def native():
    folder=directory();path=folder/'native-v2.json';r=read_json(folder/'reference.json')
    if path.exists():raise FileExistsError('Preserve actual batch articulated dynamics attempt')
    assert r['passed'] and closed(r['sources_sha256']) and len(r['cases'])==72
    paths=[Path(__file__),folder/'reference.json',folder/'parameters.npz',ROOT/'tt_isaac/mujoco_batch_dynamics_runtime_v2.py',ROOT/'tt_isaac/mujoco_batch_mass_solve_runtime.py',ROOT/'tt_isaac/mujoco_batch_kinematics_runtime.py',DATA/'decplm/mujoco-adaptive/precision-kinematics-v1/metadata.npz']
    for name in ('mujoco_batch_mass_solve_reader.cpp','mujoco_mass_solve.h','mujoco_batch_state_velocity_reader.cpp','mujoco_batch_kinematics_reader.cpp','mujoco_precision_kinematics.hpp'):paths.append(ROOT/'tt_isaac/kernels'/name)
    paths.extend([ROOT/'tt_isaac/mujoco_batch_actuation_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_actuation_reader.cpp',ROOT/'tt_isaac/mujoco_batch_actuation_metadata.py',folder/'actuation-metadata.npz',folder/'actuation-metadata.json'])
    core=DATA/'decplm/parameterized-core/batch4';contract=read_json(core/'contract.json');assert contract['state']=='exported';paths.append(core/'contract.json')
    for s in contract['stages']:
        p=core/s['name']/'codegen/graph_0/main.py';assert digest(p)==s['graph_sha256'];paths.extend((core/s['name']/'codegen/graph_0').glob('*.py'))
    fixtures=[]
    for row in r['cases']:
        p=folder/row['file'];assert digest(p)==row['sha256'];paths.append(p)
        with np.load(p) as a:fixtures.append({k:a[k].copy() for k in a.files})
    hashes={**r['sources_sha256'],**{str(p):digest(p) for p in paths}};report=dict(state='running',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_dynamics_runtime_v2 import BatchDynamics
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(v,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            private=upload(np.zeros((4,224),dtype='uint32'),ttnn.uint32)
            with np.load(folder/'parameters.npz') as a:parameters={k:a[k].copy() for k in a.files}
            runtime=BatchDynamics(device,utils,private,parameters)
            # Different poses and applied-force variants coexist in each batch.
            order=[pose*4+variant for variant in range(4) for pose in range(18)]
            for start in range(0,72,4):
                ids=order[start:start+4];initial=np.stack([np.r_[fixtures[i]['input_qpos'].astype('float64'),fixtures[i]['input_qvel'].astype('float64'),0.] for i in ids]);source=upload(initial.view('uint32'),ttnn.uint32)
                inputs=[upload(np.stack([fixtures[i]['input_'+k] for i in ids])) for k in ('ctrl','qfrc_applied','xfrc_applied')]
                with device_only(utils):ttnn.copy(source,private);out=runtime(*inputs)
                arrays={k:ttnn.to_torch(v).numpy().copy() for k,v in out.items()};arrays['mass_raw']=ttnn.to_torch(runtime.mass.raw).numpy().copy().view('float64');arrays['private_after']=ttnn.to_torch(private).numpy().copy().view('float64')
                file=f'b4-v2-{start}.npz';np.savez_compressed(folder/file,**arrays);row=dict(start=start,cases=ids,file=file,sha256=digest(folder/file),passed=False);report['records'].append(row);write_json(path,report)
                np.testing.assert_array_equal(arrays['private_after'],initial);np.testing.assert_array_equal(arrays['mass_raw'][:,54:],0.)
                errors={}
                for k in FIELDS:
                    expected=np.stack([fixtures[i][k] for i in ids]);actual=arrays[k];errors[k]=float(abs(actual-expected).max())
                    assert np.isfinite(actual).all()
                    if k=='qacc_smooth':assert errors[k]*.005<1e-3
                    else:np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4,err_msg=k)
                row.update(passed=True,errors=errors);write_json(path,report);print('BATCH_DYNAMICS_NATIVE',start,errors['qacc_smooth'],flush=True)
            report.update(state='checked',passed=True,environments=72,distinct_original_states=18,applied_force_variants=4)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
