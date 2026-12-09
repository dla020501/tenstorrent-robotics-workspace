"""Complete supported batch collision execution on original full-scene poses."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():return DATA/'decplm/mujoco-adaptive/batch-collision-v1'


def sources():
    root=DATA/'decplm/mujoco-adaptive';hashes={}
    for name in ('batch-cad-v1','batch-legacy-v1','batch-sphere-v1','batch-broadphase-v1'):
        p=root/name/'audit.json';a=read_json(p)
        if not a.get('passed') or not closed(a['sources_sha256']):raise ValueError('Current verified collision components required')
        hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
    for p in [Path(__file__),ROOT/'tt_isaac/mujoco_batch_collision_runtime_v2.py',ROOT/'tt_isaac/kernels/mujoco_batch_collision_reset_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_batch_collision_group_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_batch_collision_pack_reader.cpp',ROOT/'tt_isaac/mujoco_cbox_layout.py',DATA/'decplm/runtime/schema.json',DATA/'decplm/mujoco-broadphase/fused-v1/reference.json']:
        hashes[str(p)]=digest(p)
    return hashes


def native():
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native-v2.json'
    if path.exists():raise FileExistsError('Preserve complete batch collision attempt')
    ref=read_json(DATA/'decplm/mujoco-broadphase/fused-v1/reference.json');hashes=sources()
    for c in ref['cases'][:362]:
        if digest(c['file'])!=c['sha256']:raise ValueError('Original full-scene geometry changed')
        hashes[c['file']]=c['sha256']
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],boundaries=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,started_at=now());device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_collision_runtime_v2 import BatchCollision
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(a):return ttnn.from_torch(torch.from_numpy(a.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                runtime=BatchCollision(device,utils,b)
                for start in range(0,362,b):
                    ids=[(start+e)%362 for e in range(b)];values=[]
                    for i in ids:
                        with np.load(ref['cases'][i]['file']) as a:values.append((a['geom_xpos'].copy(),a['geom_xmat'].copy()))
                    position,rotation=[np.stack(v) for v in zip(*values)];inputs=[upload(v) for v in (position,rotation)]
                    with device_only(utils,allow_control_vector=b*185):out,flags,active=runtime(*inputs)
                    ttnn.synchronize_device(device)
                    actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('dist','pos','frame'),out,strict=True)}
                    file=f'b{b}-{start}-v2.npz';np.savez_compressed(folder/file,position=position,rotation=rotation,groups=np.array(flags,dtype='uint32').reshape(b,185),status=ttnn.to_torch(runtime.status).numpy().copy(),**actual)
                    if any(not np.isfinite(v).all() for v in actual.values()):raise ValueError('Nonfinite assembled contact arrays')
                    report['records'].append(dict(batch_size=b,start=start,cases=ids,active_groups=[runtime.groups[i]['id'] for i in active],file=file,output_sha256=digest(folder/file),passed=True));report['state']='running';write_json(path,report)
                    if start%(b*8)==0:print('BATCH_COLLISION_NATIVE',b,start,len(active),flush=True)
                # Nonfinite input rejection and recovery on the same runtime.
                for field in (0,1):
                    invalid=[position.copy(),rotation.copy()];invalid[field][b-1].flat[-1]=np.nan if field==0 else np.inf
                    args=[upload(v) for v in invalid]
                    try:
                        with device_only(utils,allow_control_vector=b*185):runtime(*args)
                    except FloatingPointError as error:
                        if str(error)!='Invalid broadphase geometry':raise
                        report['boundaries'].append(dict(batch_size=b,kind='invalid-position' if field==0 else 'invalid-rotation',passed=True))
                    else:raise AssertionError('Nonfinite input accepted')
                with device_only(utils,allow_control_vector=b*185):out,flags,active=runtime(*inputs)
                for key,value in zip(('dist','pos','frame'),out,strict=True):np.testing.assert_array_equal(ttnn.to_torch(value).numpy(),actual[key])
                report['boundaries'].append(dict(batch_size=b,kind='recovery',passed=True));write_json(path,report)
            report.update(state='checked',passed=True,environments=sum(r['batch_size'] for r in report['records']),contact_slots=12495,supported_groups=46)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
