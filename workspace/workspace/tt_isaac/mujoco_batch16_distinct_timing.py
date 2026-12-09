"""Matched warm 16-environment/64-step NPU and original C throughput trials."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
CASES=list(range(0,64,4))


def directory():return DATA/'decplm/mujoco-adaptive/batch16-distinct-timing-v1'


def fixtures():
    result=[]
    for i in CASES:
        with np.load(DATA/'decplm/mujoco-adaptive/batch-dynamics-v1'/f'case-{i}.npz') as a:result.append({k:a['input_'+k].copy() for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied')})
    return result


def sources():
    p=DATA/'decplm/mujoco-adaptive/batch16-natural-v1/audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256'])
    return {**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}


def cpu():
    import mujoco
    from concurrent.futures import ThreadPoolExecutor
    assert mujoco.__version__=='3.3.2'
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'cpu.json'
    if path.exists():raise FileExistsError('Preserve CPU timing')
    hashes=sources();model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=fixtures();records=[]
    def states():
        result=[]
        for v in data:
            d=mujoco.MjData(model)
            for k,x in v.items():getattr(d,k)[:]=x
            result.append(d)
        return result
    def rollout(d):
        for _ in range(64):mujoco.mj_step(model,d)
    with ThreadPoolExecutor(max_workers=4) as pool4,ThreadPoolExecutor(max_workers=16) as pool16:
        pools={'parallel4':pool4,'parallel16':pool16}
        for mode in ('serial','parallel4','parallel16'):
            warm=states()
            if mode=='serial':
                for _ in range(64):
                    for d in warm:mujoco.mj_step(model,d)
            else:list(pools[mode].map(rollout,warm))
            for trial in range(3):
                values=states();begin=time.perf_counter_ns()
                if mode=='serial':
                    for _ in range(64):
                        for d in values:mujoco.mj_step(model,d)
                else:list(pools[mode].map(rollout,values))
                elapsed=(time.perf_counter_ns()-begin)*1e-9
                final=np.stack([np.r_[d.qpos,d.qvel,d.time] for d in values]);file=f'cpu-{mode}-{trial}.npz';np.savez_compressed(folder/file,state=final);records.append(dict(mode=mode,trial=trial,seconds=elapsed,file=file,sha256=digest(folder/file)))
    write_json(path,dict(passed=True,sources_sha256=hashes,records=records,steps=64,batch_size=16,warmup_steps=64,initial_cases=CASES,cpu_affinity=sorted(os.sched_getaffinity(0)),reset_and_output_io_timed=False,parallel_model_shared_readonly=True,checked_at=now()));print('BATCH_CPU_TIMING',[(r['mode'],r['seconds']) for r in records],flush=True)


def native():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve NPU throughput timing')
    hashes=sources();data=fixtures();initial=np.stack([np.r_[v['qpos'].astype('float64'),v['qvel'].astype('float64'),0.] for v in data]);report=dict(state='running',passed=False,sources_sha256=hashes,records=[],steps=64,batch_size=16,warmup_steps=64,initial_cases=CASES,physics_cpu_fallback=False,cpu_speedup_verified=False,reset_and_output_io_timed=False);device=world=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch16_world_control import BatchWorld
            assert TRACE_ALLOC_TRACKING
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            inputs=[ttnn.from_torch(torch.from_numpy(np.stack([v[k] for v in data])),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('ctrl','qfrc_applied','xfrc_applied')]
            with np.load(DATA/'decplm/mujoco-adaptive/batch-dynamics-v1/parameters.npz') as a:parameters={k:a[k].copy() for k in a.files}
            world=BatchWorld(device,utils,initial,parameters)
            with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):
                world.prepare(inputs)
                for _ in range(64):world(inputs)
            print('BATCH_NPU_TIMING_WARMED',flush=True)
            for trial in range(3):
                world.integrator.reset(initial);ttnn.synchronize_device(device);before=[p.replays for p in world.traced_programs]
                with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):
                    begin=time.perf_counter_ns()
                    for _ in range(64):world(inputs)
                    ttnn.synchronize_device(device);elapsed=(time.perf_counter_ns()-begin)*1e-9
                final=ttnn.to_torch(world.integrator.state).numpy().copy().view('float64');assert np.isfinite(final).all();file=f'native-{trial}.npz';np.savez_compressed(folder/file,state=final)
                report['records'].append(dict(trial=trial,seconds=elapsed,file=file,sha256=digest(folder/file),trace_replays=[p.replays-n for p,n in zip(world.traced_programs,before,strict=True)]));write_json(path,report);print('BATCH_NPU_TIMING',trial,elapsed,flush=True)
            report.update(state='checked',passed=True,trace_allocation_tracking=True)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if world is not None:
                    for p in world.traced_programs:
                        if p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


def audit():
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');c=read_json(folder/'cpu.json')
    if path.exists():raise FileExistsError('Preserve throughput independent audit')
    assert n['passed'] and c['passed'] and closed(n['sources_sha256']) and closed(c['sources_sha256']) and n['trace_allocation_tracking']
    for report in (n,c):assert report['steps']==64 and report['batch_size']==16 and report['warmup_steps']==64 and report['initial_cases']==CASES and report['reset_and_output_io_timed'] is False
    assert [r['trial'] for r in n['records']]==list(range(3));assert [(r['mode'],r['trial']) for r in c['records']]==[(m,i) for m in ('serial','parallel4','parallel16') for i in range(3)]
    hashes={**n['sources_sha256'],**c['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(folder/'cpu.json'):digest(folder/'cpu.json')};expected=None;maxpos=maxvel=0.
    for row in c['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'] and row['seconds']>0;hashes[str(p)]=digest(p)
        with np.load(p) as a:state=a['state'].copy()
        if expected is None:expected=state
        else:np.testing.assert_array_equal(state,expected)
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'] and row['seconds']>0 and row['trace_replays'][:6]==[64]*6;hashes[str(p)]=digest(p)
        with np.load(p) as a:state=a['state'].copy()
        pos=float(abs(state[:,:57]-expected[:,:57]).max());vel=float(abs(state[:,57:111]-expected[:,57:111]).max());assert pos<1e-4 and vel<1e-3;np.testing.assert_array_equal(state[:,111],expected[:,111]);maxpos=max(maxpos,pos);maxvel=max(maxvel,vel)
    cpu={m:float(np.median([r['seconds'] for r in c['records'] if r['mode']==m])) for m in ('serial','parallel4','parallel16')};elapsed=float(np.median([r['seconds'] for r in n['records']]));best=min(cpu,key=cpu.get);speedup=cpu[best]/elapsed
    report=dict(state='checked',passed=True,sources_sha256=hashes,matched_accuracy_verified=True,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,batch_size=16,steps=64,native_trials=3,cpu_trials=9,native_median_seconds=elapsed,cpu_median_seconds=cpu,best_cpu_mode=best,native_environment_steps_per_second=1024/elapsed,cpu_environment_steps_per_second={k:1024/v for k,v in cpu.items()},cpu_speedup_ratio=speedup,cpu_speedup_verified=speedup>1,scope='Warm sixteen-environment throughput, fixed original controls, natural routing; host dispatch/control/device execution included, initialization/reset/output I/O excluded, not isolated kernel timing',checked_at=now());write_json(path,report);print('BATCH_THROUGHPUT_AUDIT_PASS',elapsed,cpu,speedup,flush=True)

if __name__=='__main__':{'cpu':cpu,'native':native,'audit':audit}[sys.argv[1]]()
