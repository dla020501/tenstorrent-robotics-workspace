"""Physical batch implicit solve with independent environments and invalid-input recovery."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_precision_implicit import checked,directory as original,FIELDS,effective


def directory():return DATA/'decplm/mujoco-adaptive/batch-implicit-v1'


def native():
    c=checked();base=original();folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical batch implicit attempt')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_batch_implicit_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_implicit_reader.cpp',base/'contract.json']
    hashes={**c['sources_sha256'],**{str(base/k):v for k,v in c['files_sha256'].items()},**{str(p):digest(p) for p in paths}}
    with np.load(base/'metadata.npz') as a:metadata=a['real'].copy()
    fixtures=[]
    for i in range(92):
        with np.load(base/f'case-{i}.npz') as a:fixtures.append({k:a[k].copy() for k in FIELDS})
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],boundaries=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_implicit_runtime import DeviceBatchImplicit
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(v):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                runtime=DeviceBatchImplicit(device,utils,metadata,b)
                for start in range(0,92,b):
                    ids=[(start+e)%92 for e in range(b)];values=[np.stack([fixtures[i][k] for i in ids]) for k in FIELDS];inputs=[upload(v) for v in values]
                    with device_only(utils,allow_control_vector=b):out=runtime(*inputs)
                    actual=ttnn.to_torch(out).numpy().copy();raw=ttnn.to_torch(runtime.raw).numpy().copy().view('float64');status=ttnn.to_torch(runtime.status).numpy().copy()
                    file=f'b{b}-{start}.npz';np.savez_compressed(folder/file,output=actual,raw=raw,status=status)
                    errors=[]
                    for e,i in enumerate(ids):
                        matrix,rhs=effective(fixtures[i],metadata);expected=np.linalg.solve(matrix,rhs)
                        np.testing.assert_allclose(raw[e,:54],expected,rtol=1e-10,atol=1e-9);np.testing.assert_array_equal(actual[e],raw[e,:54].astype('float32'));errors.append(float(abs(raw[e,:54]-expected).max()))
                    np.testing.assert_array_equal(status[:,0],0);np.testing.assert_array_equal(status[:,1],54)
                    report['records'].append(dict(batch_size=b,start=start,cases=ids,file=file,output_sha256=digest(folder/file),passed=True,errors=errors));write_json(path,report)
                baseline=[np.stack([fixtures[e][k] for e in range(b)]) for k in FIELDS];baseline_output=None
                for kind in ('baseline','singular','mass-nan','moment-inf','smooth-nan','constraint-inf','recovery'):
                    values=[v.copy() for v in baseline];bad=1
                    if kind=='singular':values[0][bad]=0;values[1][bad]=0
                    elif kind=='mass-nan':values[0][bad,0,0]=np.nan
                    elif kind=='moment-inf':values[1][bad,0,0]=np.inf
                    elif kind=='smooth-nan':values[2][bad,0]=np.nan
                    elif kind=='constraint-inf':values[3][bad,0]=np.inf
                    inputs=[upload(v) for v in values];rejected=False
                    try:
                        with device_only(utils,allow_control_vector=b):runtime(*inputs)
                    except ValueError as error:
                        if 'Invalid batch implicit system' not in str(error):raise
                        rejected=True
                    raw=ttnn.to_torch(runtime.raw).numpy().copy().view('float64');status=ttnn.to_torch(runtime.status).numpy().copy();output=ttnn.to_torch(runtime.output).numpy().copy()
                    if kind in ('baseline','recovery'):assert not rejected;np.testing.assert_array_equal(status[:,0],0)
                    else:
                        assert rejected;mask=np.zeros(b,dtype='uint32');mask[bad]=1;np.testing.assert_array_equal(status[:,0],mask);assert np.isnan(raw[bad,:54]).all()
                    if baseline_output is None:baseline_output=(raw.copy(),output.copy())
                    else:
                        keep=[e for e in range(b) if kind=='recovery' or e!=bad]
                        np.testing.assert_array_equal(raw[keep],baseline_output[0][keep]);np.testing.assert_array_equal(output[keep],baseline_output[1][keep])
                    file=f'b{b}-{kind}.npz';np.savez_compressed(folder/file,raw=raw,output=output,status=status,**{k:v for k,v in zip(FIELDS,values)})
                    report['boundaries'].append(dict(batch_size=b,kind=kind,file=file,output_sha256=digest(folder/file),passed=True,rejected=rejected));write_json(path,report)
                print('BATCH_IMPLICIT_NATIVE',b,flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']),distinct_original_inputs=92,batch_sizes=[4,16],invalid_cases=10)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
