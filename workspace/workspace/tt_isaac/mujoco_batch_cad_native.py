"""Batch original CAD families using independently audited single-scene inputs."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_cad_runtime import KERNELS


def directory():return DATA/'decplm/mujoco-adaptive/batch-cad-v1'


def catalog():
    root=DATA/'decplm/mujoco-adaptive';groups=[];hashes={}
    for name in ('cad-extended-scene-v1','nativeccd-noc-scene-v1','cad-legacy-scene-v1'):
        folder=root/name;c=read_json(folder/'contract.json');a=read_json(folder/'audit.json');n=read_json(folder/'native.json')
        if not a.get('passed') or not a.get('native_geometry_verified') or not closed(c['sources_sha256']) or a['contract_sha256']!=digest(folder/'contract.json') or a['native_sha256']!=digest(folder/'native.json'):raise ValueError('Current original CAD scene audit required')
        hashes.update(c['sources_sha256'])
        for f in ('contract.json','audit.json','native.json'):hashes[str(folder/f)]=digest(folder/f)
        for group in dict.fromkeys(r['group'] for r in n['cases']):
            rows=[r for r in n['cases'] if r['group']==group];r=rows[0];family=r.get('family','convex');meta=folder/(family+'-metadata.npz' if name=='cad-extended-scene-v1' else 'metadata.npz')
            hashes[str(meta)]=digest(meta)
            for row in rows:
                p=folder/row['output_file']
                if digest(p)!=row['output_sha256']:raise ValueError('Original native geometry changed')
                hashes[str(p)]=digest(p)
            groups.append(dict(group=group,family=family,folder=str(folder),metadata=str(meta),start=r['start'],stop=r['stop'],slots=r['slots'],rows=rows))
    if len(groups)!=37:raise ValueError('All 37 CAD groups required')
    for family,subdir in [('plane','cplanemesh-v1'),('additional','cad-additional-v1'),('convex','nativeccd-noc-v1')]:
        for f in ('geometry.npz','oracle.so'):hashes[str(root/subdir/f)]=digest(root/subdir/f)
    for p in [Path(__file__),ROOT/'tt_isaac/mujoco_batch_cad_runtime.py',*[ROOT/'tt_isaac/kernels'/k for k in KERNELS.values()]]:hashes[str(p)]=digest(p)
    return groups,hashes


def schedule(groups):
    return [(b,g,start,[(start+e)%len(g['rows']) for e in range(b)]) for b in (4,16) for g in groups for start in (range(0,len(g['rows']),4) if b==4 else [0])]


def native():
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical batch CAD attempt')
    groups,hashes=catalog();report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],batch_sizes=[4,16],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_cad_runtime import DeviceBatchCADContacts
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(DATA/'decplm/mujoco-adaptive/cplanemesh-v1/geometry.npz') as a:vertices=a['vertices'].copy()
            def upload(v,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            vertex=upload(vertices.view('uint32'),ttnn.uint32);key=None
            for b,g,start,ids in schedule(groups):
                if key!=(b,g['group']):
                    with np.load(g['metadata']) as a:metadata=a['packed'][g['start']:g['stop']].copy()
                    detector=DeviceBatchCADContacts(device,utils,metadata,vertices,g['slots'],g['family'],b,vertex);key=(b,g['group'])
                arrays=[]
                for i in ids:
                    with np.load(Path(g['folder'])/g['rows'][i]['output_file']) as a:arrays.append({k:a[k].copy() for k in a.files})
                positions=np.stack([a['position'] for a in arrays]);rotations=np.stack([a['rotation'] for a in arrays]);inputs=[upload(positions),upload(rotations)]
                with device_only(utils):out=detector(*inputs)
                ttnn.synchronize_device(device)
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('dist','pos','frame'),out,strict=True)}
                actual['counts']=ttnn.to_torch(detector.outputs[3]).numpy().copy().reshape(b,detector.pairs,16)
                file=f'b{b}-{g["group"]}-{start}.npz';np.savez_compressed(folder/file,position=positions,rotation=rotations,**actual)
                row=dict(batch_size=b,group=g['group'],family=g['family'],start=start,cases=ids,file=file,output_sha256=digest(folder/file),passed=False);report['records'].append(row);write_json(path,report)
                for e,a in enumerate(arrays):
                    for k in ('dist','pos','frame'):np.testing.assert_allclose(actual[k][e],a[k],rtol=1e-6,atol=2e-7)
                    for col in (0,1,9):np.testing.assert_array_equal(actual['counts'][e,:,col],a['counts'][:,col])
                row['passed']=True;report['state']='running';write_json(path,report)
                if start==0:print('BATCH_CAD_NATIVE',b,g['group'],flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']),groups=37)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
