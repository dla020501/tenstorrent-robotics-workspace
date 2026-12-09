"""Original C integration reference and device checks using original FP64 implicit outputs."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():return DATA/'decplm/mujoco-adaptive/batch-raw-integrator-v1'


def prepare():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=directory().parent;folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve FP64 integration reference')
    proof=read_json(root/'batch-implicit-v1/audit.json');n=read_json(root/'batch-implicit-v1/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
    sources={**proof['sources_sha256'],str(root/'batch-implicit-v1/audit.json'):digest(root/'batch-implicit-v1/audit.json'),str(Path(__file__)):digest(__file__)};accelerations={}
    for row in n['records']:
        if row['batch_size']!=16:continue
        p=root/'batch-implicit-v1'/row['file'];assert digest(p)==row['output_sha256'];sources[str(p)]=digest(p)
        with np.load(p) as z:
            for lane,case in enumerate(row['cases']):accelerations.setdefault(case,z['raw'][lane].copy())
    assert set(accelerations)==set(range(92));model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));initial=[]
    for case in range(16):
        p=root/'batch-dynamics-v1'/f'case-{4*case}.npz';sources[str(p)]=digest(p)
        with np.load(p) as z:initial.append(np.r_[z['input_qpos'].astype('float64'),z['input_qvel'].astype('float64'),0.])
    initial=np.stack(initial);raw=np.stack([[accelerations[(step+lane)%92] for lane in range(16)] for step in range(64)])
    masks=np.zeros((64,16),np.uint32);masks[17,1::2]=1;masks[33,::2]=1
    for b in (4,16):
        state=initial[:b].copy();out=[];pre=[];post=[]
        for step in range(64):
            pre.append(state.copy());state[masks[step,:b].astype(bool)]=initial[:b][masks[step,:b].astype(bool)];post.append(state.copy())
            for lane in range(b):
                state[lane,57:111]+=raw[step,lane,:54]*.005;mujoco.mj_integratePos(model,state[lane,:57],state[lane,57:111],.005);state[lane,111]+=.005
            out.append(state.copy())
        p=folder/f'reference-{b}.npz';np.savez_compressed(p,initial=initial[:b],raw_acceleration=raw[:,:b],reset_masks=masks[:,:b],state=np.stack(out),before=np.stack(pre),after=np.stack(post));sources[str(p)]=digest(p)
    write_json(path,dict(passed=True,sources_sha256=sources,batch_sizes=[4,16],steps=64,environments=1280,checked_at=now()));print('RAW_INTEGRATOR_REFERENCE_PASS')


def native():
    folder=directory();path=folder/'native.json';r=read_json(folder/'reference.json');assert r['passed'] and closed(r['sources_sha256'])
    if path.exists():raise FileExistsError('Preserve FP64 integration native')
    sources={**r['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json')}
    for name in ('mujoco_batch_raw_integrator.py','mujoco_batch_integrator_runtime.py','kernels/mujoco_batch_integrator_raw_reader.cpp','kernels/mujoco_precision_integrator.hpp'):
        p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
    report=dict(passed=False,state='running',sources_sha256=sources,records=[]);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from .generated_runtime import device_only
            from .mujoco_batch_integrator_runtime import DeviceBatchIntegrator
            from .mujoco_batch_raw_integrator import RawIntegration
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=tt.FabricConfig.DISABLED)
            with np.load(folder.parent/'precision-integrator-v1/metadata.npz') as z:joints=z['joints'].copy()
            def upload(x,dtype):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                with np.load(folder/f'reference-{b}.npz') as z:ref={k:z[k].copy() for k in z.files}
                base=DeviceBatchIntegrator(device,utils,joints,ref['initial']);slot=upload(ref['raw_acceleration'][0].view('uint32'),tt.uint32);runtime=RawIntegration(base,slot);dummy=upload(np.zeros((b,54),np.float32),tt.float32);records=[];maxerr=0.
                for step in range(64):
                    mask=ref['reset_masks'][step];before=tt.to_torch(base.state).numpy().copy().view('float64')
                    if mask.any():base.reset(ref['initial'],mask.tolist())
                    after=tt.to_torch(base.state).numpy().copy().view('float64');assert after[mask==0].tobytes()==before[mask==0].tobytes() and after[mask==1].tobytes()==ref['initial'][mask==1].tobytes()
                    temporary=upload(ref['raw_acceleration'][step].view('uint32'),tt.uint32);tt.copy(temporary,slot);del temporary
                    with device_only(utils):runtime(dummy)
                    actual=tt.to_torch(base.state).numpy().copy().view('float64');np.testing.assert_allclose(actual,ref['state'][step],rtol=1e-12,atol=1e-12);maxerr=max(maxerr,float(abs(actual-ref['state'][step]).max()));records.append(actual)
                p=folder/f'native-{b}.npz';np.savez_compressed(p,state=np.stack(records));sources[str(p)]=digest(p);report['records'].append(dict(batch_size=b,steps=64,passed=True,maximum_error=maxerr));print('RAW_INTEGRATOR_NATIVE_PASS',b,maxerr,flush=True)
            report.update(passed=True,state='checked',environments=1280,reset_isolation_verified=True,independent_original_c_verified=True)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':{'prepare':prepare,'native':native}[sys.argv[1]]()
