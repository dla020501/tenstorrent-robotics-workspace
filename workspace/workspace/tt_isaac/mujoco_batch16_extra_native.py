"""Physical five-provider expansion on real trajectory and loaded witnesses."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch16_extra_contacts import directory


def schedule(groups):
    return [(b,g,s,[(s+e)%1025 for e in range(b)]) for b in (4,16) for g in groups for s in range(0,1025,b)]


def inputs(folder,reference,g):
    with np.load(reference['geometry']) as a:values=[(a[f'position-{e}-{s}'].copy(),a[f'rotation-{e}-{s}'].copy()) for e in range(16) for s in range(64)]
    with np.load(folder/(g['group']+'-loaded.npz')) as a:values.append((a['position'].copy(),a['rotation'].copy()))
    return values


def native():
    folder=directory();path=folder/'native.json';r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256'])
    if path.exists():raise FileExistsError('Preserve extra provider native attempt')
    report=dict(state='running',passed=False,pid=os.getpid(),sources_sha256={**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json'),str(Path(__file__)):digest(__file__)},records=[],physics_cpu_fallback=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_cad_runtime import DeviceBatchCADContacts
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(folder.parent/'cplanemesh-v1/geometry.npz') as a:vertices=a['vertices'].copy()
            def upload(v,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            vertex=upload(vertices.view('uint32'),ttnn.uint32);key=None
            for b,g,start,ids in schedule(r['groups']):
                if key!=(b,g['group']):
                    with np.load(folder/(g['group']+'-metadata.npz')) as a:metadata=a['packed'].copy()
                    detector=DeviceBatchCADContacts(device,utils,metadata,vertices,g['slots'],g['family'],b,vertex);fixtures=inputs(folder,r,g);key=(b,g['group'])
                position=np.stack([fixtures[i][0] for i in ids]);rotation=np.stack([fixtures[i][1] for i in ids]);values=[upload(position),upload(rotation)]
                with device_only(utils):out=detector(*values)
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('dist','pos','frame'),out,strict=True)};actual['counts']=ttnn.to_torch(detector.outputs[3]).numpy().copy().reshape(b,g['pairs'],16)
                file=f'b{b}-{g["group"]}-{start}.npz';np.savez_compressed(folder/file,**actual)
                for k in ('dist','pos','frame'):assert np.isfinite(actual[k]).all()
                np.testing.assert_array_equal(actual['counts'][:,:,9],0)
                report['records'].append(dict(batch_size=b,group=g['group'],start=start,cases=ids,file=file,sha256=digest(folder/file)));write_json(path,report)
                if start==0:print('EXTRA_CONTACT_NATIVE',b,g['group'],flush=True)
            report.update(state='executed',passed=True,environments=sum(r['batch_size'] for r in report['records']))
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':native()
