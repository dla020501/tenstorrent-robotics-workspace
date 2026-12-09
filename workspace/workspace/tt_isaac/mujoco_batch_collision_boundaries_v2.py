"""Physical active/inactive error injection and unsupported-group rejection."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_collision_native_v2 import directory,sources


def native():
    folder=directory();path=folder/'boundaries-v2.json';a=read_json(folder/'audit.json')
    if path.exists():raise FileExistsError('Preserve collision boundary proof')
    if not a.get('passed') or not closed(a['sources_sha256']):raise ValueError('Independent complete collision audit required')
    hashes={**sources(),str(folder/'audit.json'):digest(folder/'audit.json'),str(__file__):digest(__file__),str(folder/'b4-0-v2.npz'):digest(folder/'b4-0-v2.npz')}
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=hashes,cases=[],complete_batched_physics_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_collision_runtime_v2 import BatchCollision,route
            from .decplm_replay_probe import BroadphaseOracle
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED);runtime=BatchCollision(device,utils,4)
            def upload(v,dtype=ttnn.float32):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            with np.load(folder/'b4-0-v2.npz') as data:position,rotation=[data[k].copy() for k in ('position','rotation')]
            inputs=[upload(v) for v in (position,rotation)]
            with device_only(utils,allow_control_vector=740):outputs,flags,active=runtime(*inputs)
            baseline=[ttnn.to_torch(v).numpy().copy() for v in outputs];group=0;spec=runtime.groups[group];provider=runtime.providers[spec['id']]
            env=next(e for e in range(4) if flags[e*185+group]);row=env*provider.pairs
            originals=[ttnn.to_torch(v).numpy().copy() for v in provider.outputs];original_flags=ttnn.to_torch(runtime.broadphase.raw_groups).numpy().copy()
            def restore():
                for value,target in zip(originals,provider.outputs,strict=True):ttnn.copy(upload(value,ttnn.uint32 if value.dtype==np.uint32 else ttnn.float32),target)
                ttnn.copy(upload(original_flags,ttnn.uint32),runtime.broadphase.raw_groups)
            for kind,index,number in [('count-overflow',3,np.uint32(0xffffffff)),('distance-nan',0,np.nan),('position-inf',1,np.inf),('frame-nan',2,np.nan)]:
                restore();bad=originals[index].copy();bad[row,0]=number;ttnn.copy(upload(bad,ttnn.uint32 if index==3 else ttnn.float32),provider.outputs[index])
                try:
                    with device_only(utils,allow_control_vector=740):runtime.assemble(active)
                except FloatingPointError as error:
                    if str(error)!='Invalid active narrowphase contact output/diagnostic':raise
                else:raise AssertionError('Active corrupt contact accepted')
                status=ttnn.to_torch(runtime.status).numpy().copy();np.testing.assert_array_equal(status[:,0],np.eye(4,dtype='uint32')[env])
                file=kind+'-v2.npz';np.savez(folder/file,status=status,invalid=bad,environment=env)
                report['cases'].append(dict(kind=kind,passed=True,file=file,sha256=digest(folder/file)));write_json(path,report)
            # Same corrupt output in an explicitly disabled environment must
            # retain inactive defaults and leave all other environments exact.
            restore();mask=original_flags.copy();mask[env,group]=0;ttnn.copy(upload(mask,ttnn.uint32),runtime.broadphase.raw_groups)
            for index,number in ((0,np.nan),(3,np.uint32(0xffffffff))):
                bad=originals[index].copy();bad[row,0]=number;ttnn.copy(upload(bad,ttnn.uint32 if index==3 else ttnn.float32),provider.outputs[index])
            with device_only(utils,allow_control_vector=740):outputs=runtime.assemble(active)
            actual=[ttnn.to_torch(v).numpy().copy() for v in outputs];wanted=[v.copy() for v in baseline];start,stop=spec['contact_start'],spec['contact_stop']
            wanted[0][env,start:stop]=1.;wanted[1][env,start:stop]=0.;wanted[2][env,start:stop]=np.eye(3,dtype='float32')
            for v,w in zip(actual,wanted,strict=True):np.testing.assert_array_equal(v,w)
            file='inactive-error-v2.npz';np.savez_compressed(folder/file,**{f'actual{i}':v for i,v in enumerate(actual)},**{f'expected{i}':v for i,v in enumerate(wanted)})
            report['cases'].append(dict(kind='inactive-error',passed=True,file=file,sha256=digest(folder/file)))
            restore()
            with device_only(utils,allow_control_vector=740):outputs,_,_=runtime(*inputs)
            for v,w in zip(outputs,baseline,strict=True):np.testing.assert_array_equal(ttnn.to_torch(v).numpy(),w)
            report['cases'].append(dict(kind='recovery',passed=True))
            # Synthetic finite all-overlapping geometry intentionally activates
            # unsupported groups; this is a dispatcher boundary, not a scene pose.
            oracle=BroadphaseOracle(DATA/'decplm')
            values=[np.zeros((118,3),dtype='float32'),np.broadcast_to(np.eye(3,dtype='float32'),(118,3,3)).copy()]
            _,candidate=oracle.evaluate(*values)
            unsupported=[g['id'] for g,f in zip(runtime.groups,candidate) if f and g['id'] not in runtime.providers]
            if not unsupported:raise AssertionError('Synthetic unsupported fixture did not activate unsupported groups')
            fixture=folder/'unsupported-synthetic-v2.npz';np.savez(fixture,position=values[0],rotation=values[1]);report['sources_sha256'][str(fixture)]=digest(fixture)
            values=[np.stack([v]*4) for v in values];args=[upload(v) for v in values];before=runtime.calls
            try:
                with device_only(utils,allow_control_vector=740):runtime(*args)
            except ValueError as error:
                if not str(error).startswith('Unsupported active collision group '):raise
            else:raise AssertionError('Unsupported geometry accepted')
            if runtime.calls!=before:raise AssertionError('Unsupported group reached narrowphase')
            report['cases'].append(dict(kind='unsupported-group',passed=True,input_file=str(fixture),synthetic_geometry=True,groups=unsupported))
            report.update(state='checked',passed=True,active_error_cases=4,inactive_error_isolated=True,recovery_verified=True,unsupported_group_rejected_before_narrowphase=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    print('BATCH_COLLISION_BOUNDARIES_PASS',len(report['cases']),flush=True)
    return report

if __name__=='__main__':native()
