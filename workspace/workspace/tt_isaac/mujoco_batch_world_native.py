"""Full device steps from private states, controls and applied external forces."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():return DATA/'decplm/mujoco-adaptive/batch-world-v1'


def native():
    root=DATA/'decplm/mujoco-adaptive';folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve actual full-batch candidate')
    hashes={}
    for name,file in [('batch-implicit-v1','handoff-audit.json'),('batch-collision-solver-v1','audit.json'),('batch-dynamics-v1','native-v2.json')]:
        p=root/name/file;a=read_json(p);assert closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
    for p in [Path(__file__),ROOT/'tt_isaac/mujoco_batch_world.py']:hashes[str(p)]=digest(p)
    source=root/'batch-dynamics-v1';fixtures=[]
    for i in range(72):
        with np.load(source/f'case-{i}.npz') as a:fixtures.append({k:a[k].copy() for k in a.files})
    report=dict(state='running',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],physics_cpu_fallback=False,complete_batched_physics_verified=False,cpu_speedup_verified=False,graph_execution='persistent eager; no timing or trace claim');device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_world import BatchWorld
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(v):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            order=[pose*4+variant for variant in range(4) for pose in range(18)];batches=[]
            for start in range(0,72,4):
                ids=order[start:start+4];initial=np.stack([np.r_[fixtures[i]['input_qpos'].astype('float64'),fixtures[i]['input_qvel'].astype('float64'),0.] for i in ids]);inputs=[upload(np.stack([fixtures[i]['input_'+k] for i in ids])) for k in ('ctrl','qfrc_applied','xfrc_applied')];batches.append((ids,initial,inputs))
            with np.load(source/'parameters.npz') as a:parameters={k:a[k].copy() for k in a.files}
            world=BatchWorld(device,utils,batches[0][1],parameters)
            with device_only(utils,allow_control_vector=740,allow_control_scalars=True):world.prepare(batches[0][2])
            for batch,(ids,initial,inputs) in enumerate(batches):
                world.integrator.reset(initial)
                with device_only(utils,allow_control_vector=740,allow_control_scalars=True):world(inputs)
                actual=dict(state=ttnn.to_torch(world.integrator.state).numpy().copy().view('float64'),acceleration=ttnn.to_torch(world.acceleration).numpy().copy(),qacc=ttnn.to_torch(world.solved[0]).numpy().copy(),constraint=ttnn.to_torch(world.solved[2]).numpy().copy(),force=ttnn.to_torch(world.solved[1]).numpy().copy(),groups=np.asarray(world.flags).reshape(4,185),iterations=world.iterations,full_mask=np.asarray(world.mask))
                for k in ('qM','qfrc_smooth','qacc_smooth','actuator_moment'):actual[k]=ttnn.to_torch(world.fields[k]).numpy().copy()
                for k,v in zip(('dist','pos','frame'),world.contacts):actual[k]=ttnn.to_torch(v).numpy().copy()
                file=f'batch-{batch}.npz';np.savez_compressed(folder/file,**actual)
                for v in actual.values():assert np.isfinite(v).all()
                report['records'].append(dict(batch=batch,cases=ids,file=file,sha256=digest(folder/file),finite=True));write_json(path,report);print('BATCH_WORLD_NATIVE',batch,ids,world.iterations.tolist(),flush=True)
            report.update(state='executed',passed=True,environments=72,original_states=18)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report

if __name__=='__main__':native()
