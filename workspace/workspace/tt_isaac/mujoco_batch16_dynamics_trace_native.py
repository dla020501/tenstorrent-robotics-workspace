"""Sixteen private states through full articulated dynamics, compared with batch4."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest,Program
from .mujoco_g29_status import closed


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-dynamics-trace-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batch16 dynamics attempt')
    source=root/'batch-dynamics-v1';ref=read_json(source/'reference.json');assert ref['passed'] and closed(ref['sources_sha256']) and len(ref['cases'])==72
    sources={**ref['sources_sha256'],str(source/'reference.json'):digest(source/'reference.json'),str(Path(__file__)):digest(__file__)}
    for p in (root/'batch-world-v1/outer_dot-proof.json',DATA/'decplm/parameterized-core/batch16-opt-v2/prepare.json'):
        a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
        if 'outputs_sha256' in a:assert closed(a['outputs_sha256']);sources.update(a['outputs_sha256'])
    for name in ('mujoco_batch16_dynamics_trace.py','mujoco_batch16_dynamics_runtime_v2.py','mujoco_batch16_actuation_runtime.py'):p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
    fixtures=[]
    for row in ref['cases']:
        p=source/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:fixtures.append({k:z[k].copy() for k in z.files})
    report=dict(state='running',passed=False,sources_sha256=sources,records=[],batch_size=16,complete_batched_physics_verified=False,cpu_speedup_verified=False,physics_cpu_fallback=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from .generated_runtime import device_only
            from .mujoco_batch16_dynamics_trace import BatchDynamics as New
            from .mujoco_batch_dynamics_runtime_v2 import BatchDynamics as Old
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            def upload(x,dtype=tt.float32):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            private16=upload(np.zeros((16,224),dtype='uint32'),tt.uint32);private4=upload(np.zeros((4,224),dtype='uint32'),tt.uint32)
            with np.load(source/'parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            new=New(device,utils,private16,parameters);old=Old(device,utils,private4,parameters)
            old.contract=read_json(root/'batch-force-only-v1/contract.json');old.programs['fwd_acceleration']=Program(root/'batch-force-only-v1/codegen/graph_0',utils)
            for name in ('com_pos','crb','fwd_velocity'):old.programs[name]=Program(root/'articulated-exact-v1'/name/'codegen/graph_0',utils)
            def execute(runtime,private,ids):
                initial=np.stack([np.r_[fixtures[i]['input_qpos'].astype('float64'),fixtures[i]['input_qvel'].astype('float64'),0.] for i in ids]);state=upload(initial.view('uint32'),tt.uint32)
                inputs=[upload(np.stack([fixtures[i]['input_'+k] for i in ids])) for k in ('ctrl','qfrc_applied','xfrc_applied')]
                with device_only(utils):
                    tt.copy(state,private)
                    if hasattr(runtime,"prepare") and not runtime.prepared:runtime.prepare(inputs)
                    outputs=runtime(*inputs)
                arrays={k:tt.to_torch(v).numpy().copy() for k,v in outputs.items()};arrays['mass_raw']=tt.to_torch(runtime.mass.raw).numpy().copy().view('float64');arrays['private_after']=tt.to_torch(private).numpy().copy().view('float64')
                assert arrays['private_after'].tobytes()==initial.tobytes() and all(np.isfinite(v).all() for v in arrays.values());return arrays
            order=[pose*4+variant for variant in range(4) for pose in range(18)]
            for start in range(0,72,16):
                ids=[order[(start+e)%72] for e in range(16)];actual=execute(new,private16,ids);parts=[execute(old,private4,ids[i:i+4]) for i in range(0,16,4)]
                expected={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};file=f'b16-{start}.npz';baseline=f'b4-reference-{start}.npz';np.savez_compressed(folder/file,**actual);np.savez_compressed(folder/baseline,**expected)
                row=dict(start=start,cases=ids,file=file,sha256=digest(folder/file),baseline=baseline,baseline_sha256=digest(folder/baseline),passed=False);report['records'].append(row);write_json(path,report)
                assert set(actual)==set(expected)
                errors={}
                for k in actual:
                    errors[k]=float(abs(actual[k]-expected[k]).max())
                    assert actual[k].shape==expected[k].shape and actual[k].dtype==expected[k].dtype and actual[k].tobytes()==expected[k].tobytes(),(k,errors[k])
                row.update(passed=True,bit_exact=True,fields=len(actual));write_json(path,report);print('BATCH16_DYNAMICS_PASS',start,len(actual),flush=True)
            report.update(trace_allocation_tracking=True,captured_programs=len(new.programs),trace_replays=[p.replays for p in new.programs.values()],state='checked',passed=True,environments=80,distinct_cases=72,distinct_original_states=18,applied_force_variants=4,bit_exact_batch4=True)
        except BaseException as e:report.update(state='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            if device is not None:
                import ttnn as tt
                if "new" in locals():
                    for p in new.programs.values():
                        if p.trace is not None:tt.release_trace(device,p.trace)
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
