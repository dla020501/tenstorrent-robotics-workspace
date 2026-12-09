"""Seven remaining original contact groups, including complete box capacity."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_legacy_runtime import KERNELS


def directory():return DATA/'decplm/mujoco-adaptive/batch-legacy-v1'


def catalog():
    root=DATA/'decplm/mujoco-adaptive';jobs=[];hashes={}
    def seal(p):hashes[str(p)]=digest(p)
    for name,family in [('nativeccd-scene-v1','mesh'),('nativeccd-box-scene-v1','boxmesh')]:
        folder=root/name;c=read_json(folder/'contract.json');a=read_json(folder/'audit.json');n=read_json(folder/'native.json')
        if not a.get('passed') or not closed(c['sources_sha256']) or a['native_sha256']!=digest(folder/'native.json'):raise ValueError('Original CCD proof required')
        hashes.update(c['sources_sha256'])
        for f in ('contract.json','audit.json','native.json','metadata.npz','oracle.so'):seal(folder/f)
        with np.load(folder/'metadata.npz') as a:meta=a['packed'].copy()
        for group in dict.fromkeys(r['group'] for r in n['cases']):
            rows=[r for r in n['cases'] if r['group']==group];r=rows[0];items=[]
            for row in rows:
                p=folder/row['output_file'];seal(p)
                if hashes[str(p)]!=row['output_sha256']:raise ValueError('Original geometry changed')
                items.append(str(p))
            jobs.append(dict(group=group,family=family,slots=r['slots'],metadata=meta[r['start']:r['stop']].copy(),files=items))
    for name in ('cplane-v1','cbox-scene-v1'):
        folder=root/name;ref=read_json(folder/('reference.json' if name=='cplane-v1' else 'contract.json'));hashes.update(ref['sources_sha256'])
        if not closed(ref['sources_sha256']):raise ValueError('Original plane/box source changed')
        seal(folder/('reference.json' if name=='cplane-v1' else 'contract.json'));seal(folder/'native.json')
        if name=='cplane-v1':
            n=read_json(folder/'native.json')
            if not n.get('passed'):raise ValueError('Original plane proof required')
            files=[folder/f"case-{r['case']}.npz" for r in n['cases']]
            with np.load(files[0]) as a:meta=a['metadata'].copy()
            meta[:,2:]=meta[:,2:].copy().view('float64').astype('float32').astype('float64').view('uint32')
            jobs.append(dict(group='g0',family='plane',slots=4,metadata=meta,files=[str(p) for p in files]))
            for p in files:seal(p)
        else:
            a=read_json(folder/'audit.json');seal(folder/'audit.json')
            if not a.get('passed'):raise ValueError('Original box audit required')
            n=read_json(folder/'native.json');normal=n['cases'][:20]
            with np.load(folder/'layout.npz') as a:meta=a['metadata'].copy()
            seal(folder/'layout.npz');meta[:,2:]=meta[:,2:].copy().view('float64').astype('float32').astype('float64').view('uint32')
            jobs.append(dict(group='g14',family='box',slots=50,metadata=meta,files=[str(folder/r['output_file']) for r in normal]))
            for row in n['cases']:
                p=folder/row['output_file'];seal(p)
                if hashes[str(p)]!=row['output_sha256']:raise ValueError('Original box output changed')
            for row in n['cases'][20:]:
                p=folder/row['file'];seal(p)
                with np.load(p) as a:meta=a['metadata'].copy()
                jobs.append(dict(group='g14',family='box',slots=50,metadata=meta,files=[str(folder/row['output_file'])],witness=row['minimum_contacts']))
    for p in [Path(__file__),ROOT/'tt_isaac/mujoco_batch_legacy_runtime.py',*[ROOT/'tt_isaac/kernels'/k for k in KERNELS.values()]]:seal(p)
    return jobs,hashes


def schedule(jobs):return [(b,j,start,[(start+e)%len(job['files']) for e in range(b)]) for b in (4,16) for j,job in enumerate(jobs) for start in range(0,len(job['files']),b)]


def native():
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batch legacy attempt')
    jobs,hashes=catalog();report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_legacy_runtime import DeviceBatchLegacyContacts
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED);key=None
            for b,j,start,ids in schedule(jobs):
                job=jobs[j]
                if key!=(b,j):detector=DeviceBatchLegacyContacts(device,utils,job['metadata'],job['slots'],job['family'],b);key=(b,j)
                arrays=[]
                for i in ids:
                    with np.load(job['files'][i]) as a:arrays.append({k:a[k].copy() for k in a.files})
                positions=np.stack([a['position'] for a in arrays]);rotations=np.stack([a['rotation'] for a in arrays])
                inputs=[ttnn.from_torch(torch.from_numpy(v.astype('float32')),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for v in (positions,rotations)]
                with device_only(utils):out=detector(*inputs)
                ttnn.synchronize_device(device)
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('dist','pos','frame'),out,strict=True)};actual['counts']=ttnn.to_torch(detector.outputs[3]).numpy().copy().reshape(b,detector.pairs,8)
                file=f'b{b}-j{j}-{start}.npz';np.savez_compressed(folder/file,position=positions.astype('float32'),rotation=rotations.astype('float32'),metadata=job['metadata'],**actual)
                row=dict(batch_size=b,job=j,group=job['group'],family=job['family'],start=start,cases=ids,slots=job['slots'],witness=job.get('witness'),file=file,output_sha256=digest(folder/file),passed=False);report['records'].append(row);write_json(path,report)
                for v in actual.values():
                    if not np.isfinite(v).all():raise ValueError('Nonfinite native contacts')
                if (actual['counts'][:,:,0]>job['slots']).any():raise ValueError('Original capacity exceeded/error')
                if job.get('witness') and actual['counts'][:,:,0].max()<job['witness']:raise ValueError('Original box capacity witness lost')
                row['passed']=True;report['state']='running';write_json(path,report)
                if start==0:print('BATCH_LEGACY_NATIVE',b,job['group'],job.get('witness'),flush=True)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']),groups=sorted(set(j['group'] for j in jobs)))
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
