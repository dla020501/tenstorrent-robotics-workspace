"""Physical original analytic sphere contacts for 4/16 independent environments."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_sphere_reference import directory
from .mujoco_batch_sphere_runtime import KERNELS


def checked():
    folder=directory();r=read_json(folder/'reference.json',{})
    if not r.get('passed') or not r.get('original_c_verified') or len(r.get('cases',[]))!=884 or not closed(r.get('sources_sha256')) or not closed({str(folder/c['file']):c['sha256'] for c in r['cases']}):raise ValueError('Complete original C reference required')
    return r


def native():
    folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve native sphere attempt')
    ref=checked();hashes={**ref['sources_sha256'],**{str(p):digest(p) for p in [Path(__file__),folder/'reference.json',ROOT/'tt_isaac/mujoco_batch_sphere_runtime.py',*[ROOT/'tt_isaac/kernels'/k for k in KERNELS.values()]]}}
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_sphere_runtime import DeviceBatchSphereContacts
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            for b in (4,16):
                for family in ('plane','box'):
                    cases=[c for c in ref['cases'] if c['family']==family]
                    with np.load(folder/(family+'-metadata.npz')) as a:meta=a['metadata'].copy()
                    detector=DeviceBatchSphereContacts(device,utils,meta,1,family,b)
                    for start in range(0,442,b):
                        ids=[(start+e)%442 for e in range(b)];values=[]
                        for i in ids:
                            with np.load(folder/cases[i]['file']) as a:values.append({k:a[k].copy() for k in a.files})
                        positions=np.stack([v['position'] for v in values]);rotations=np.stack([v['rotation'] for v in values]);inputs=[ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for v in (positions,rotations)]
                        with device_only(utils):out=detector(*inputs)
                        ttnn.synchronize_device(device)
                        actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('dist','pos','frame'),out,strict=True)};actual['counts']=ttnn.to_torch(detector.outputs[3]).numpy().copy().reshape(b,len(meta),8)
                        file=f'actual-b{b}-{family}-{start}.npz';np.savez_compressed(folder/file,position=positions,rotation=rotations,**actual)
                        row=dict(batch_size=b,family=family,start=start,cases=ids,file=file,output_sha256=digest(folder/file),passed=False);report['records'].append(row);write_json(path,report)
                        for e,v in enumerate(values):
                            for k in ('dist','pos','frame'):np.testing.assert_allclose(actual[k][e],v[k],rtol=1e-6,atol=2e-7)
                            np.testing.assert_array_equal(actual['counts'][e,:,0],v['counts']);np.testing.assert_array_equal(actual['counts'][e,:,1:],0)
                        row['passed']=True;report['state']='running';write_json(path,report)
                    print('BATCH_SPHERE_NATIVE',b,family,flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']))
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
