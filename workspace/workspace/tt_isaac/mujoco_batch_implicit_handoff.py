"""Actual implicit acceleration -> persistent integration -> kinematics on device."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import FIELDS
from .mujoco_batch_implicit_native import directory


def native():
    folder=directory();root=folder.parent;path=folder/'handoff.json';a=read_json(folder/'audit.json')
    if path.exists():raise FileExistsError('Preserve implicit state handoff')
    assert a['passed'] and closed(a['sources_sha256'])
    paths=[Path(__file__),folder/'audit.json',ROOT/'tt_isaac/mujoco_batch_integrator_runtime.py',ROOT/'tt_isaac/mujoco_batch_kinematics_runtime.py',root/'precision-integrator-v1/metadata.npz',root/'precision-kinematics-v1/metadata.npz']
    for name in ('mujoco_batch_integrator_reader.cpp','mujoco_batch_state_reset_reader.cpp','mujoco_batch_kinematics_reader.cpp','mujoco_precision_integrator.hpp','mujoco_precision_kinematics.hpp'):paths.append(ROOT/'tt_isaac/kernels'/name)
    fixtures=[]
    for i in range(88):
        p=root/'precision-integrator-v1'/f'case-{i}.npz';paths.append(p)
        with np.load(p) as z:initial=z['initial'].copy()
        with np.load(root/'precision-implicit-v1'/f'case-{i}.npz') as z:values=[z[k].copy() for k in FIELDS]
        fixtures.append((initial,values))
    hashes={**a['sources_sha256'],**{str(p):digest(p) for p in paths}}
    report=dict(state='running',passed=False,sources_sha256=hashes,records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False,physics_cpu_fallback=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_implicit_runtime import DeviceBatchImplicit
            from .mujoco_batch_integrator_runtime import DeviceBatchIntegrator
            from .mujoco_batch_kinematics_runtime import DeviceBatchKinematics
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(root/'precision-integrator-v1/metadata.npz') as z:joints=z['joints'].copy()
            with np.load(root/'precision-kinematics-v1/metadata.npz') as z:real,integer=z['real'].copy(),z['integer'].copy()
            with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
            def upload(v):return ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for b in (4,16):
                integrator=DeviceBatchIntegrator(device,utils,joints,np.stack([fixtures[e][0] for e in range(b)]));fk=DeviceBatchKinematics(device,utils,real,integer,integrator.state);implicit=DeviceBatchImplicit(device,utils,metadata,b)
                for start in range(0,88,b):
                    ids=[(start+e)%88 for e in range(b)];initial=np.stack([fixtures[i][0] for i in ids]);inputs=[upload(np.stack([fixtures[i][1][k] for i in ids])) for k in range(4)];integrator.reset(initial)
                    with device_only(utils,allow_control_vector=b):
                        acceleration=implicit(*inputs);integrator(acceleration);fk()
                    file=f'handoff-b{b}-{start}.npz';np.savez_compressed(folder/file,acceleration=ttnn.to_torch(acceleration).numpy().copy(),raw=ttnn.to_torch(integrator.state).numpy().copy().view('float64'),fk_raw=ttnn.to_torch(fk.raw).numpy().copy().view('float64').reshape(b,-1))
                    report['records'].append(dict(batch_size=b,start=start,cases=ids,file=file,output_sha256=digest(folder/file)));write_json(path,report)
            report.update(state='executed',passed=True,environments=184,distinct_original_inputs=88)
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    print('BATCH_IMPLICIT_HANDOFF_EXECUTED',flush=True)


def audit():
    import mujoco
    from .mujoco_precision_kinematics import OUTPUTS
    assert mujoco.__version__=='3.3.2'
    folder=directory();root=folder.parent;path=folder/'handoff-audit.json';n=read_json(folder/'handoff.json')
    if path.exists():raise FileExistsError('Preserve handoff independent C audit')
    assert n['passed'] and closed(n['sources_sha256'])
    assert [(r['batch_size'],r['start'],r['cases']) for r in n['records']]==[(b,s,[(s+e)%88 for e in range(b)]) for b in (4,16) for s in range(0,88,b)]
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));bias=model.actuator_biasprm[:,2]*(model.actuator_biastype==1);sources={**n['sources_sha256'],str(folder/'handoff.json'):digest(folder/'handoff.json')}
    report=dict(state='running',passed=False,records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);maxstate=maxfk=0.
    try:
        for row in n['records']:
            p=folder/row['file'];assert digest(p)==row['output_sha256'];sources[str(p)]=digest(p)
            with np.load(p) as z:v={k:z[k].copy() for k in z.files}
            for e,i in enumerate(row['cases']):
                with np.load(root/'precision-integrator-v1'/f'case-{i}.npz') as z:state=z['initial'].copy()
                with np.load(root/'precision-implicit-v1'/f'case-{i}.npz') as z:inputs={k:z[k].astype('float64') for k in FIELDS}
                moment=inputs['actuator_moment'];matrix=inputs['qM']+.005*(np.diag(model.dof_damping)-moment.T@(bias[:,None]*moment));rhs=inputs['qfrc_smooth']+inputs['qfrc_constraint'];factor=matrix.copy();assert mujoco.mju_cholFactor(factor,1e-15)==54;acc=np.empty(54);mujoco.mju_cholSolve(acc,factor,rhs)
                # Device interface deliberately retains original FP32 acceleration.
                np.testing.assert_array_equal(v['acceleration'][e],acc.astype('float32'))
                state[57:111]+=acc.astype('float32').astype('float64')*.005;mujoco.mj_integratePos(model,state[:57],state[57:111],.005);state[111]+=.005
                np.testing.assert_allclose(v['raw'][e],state,rtol=1e-12,atol=1e-12);maxstate=max(maxstate,float(abs(v['raw'][e]-state).max()))
                d=mujoco.MjData(model);d.qpos[:]=state[:57];mujoco.mj_kinematics(model,d);wanted=np.concatenate([getattr(d,name).ravel() for name,_ in OUTPUTS]);np.testing.assert_allclose(v['fk_raw'][e,:len(wanted)],wanted,rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(v['fk_raw'][e,len(wanted):],0);maxfk=max(maxfk,float(abs(v['fk_raw'][e,:len(wanted)]-wanted).max()))
            report['records'].append({**row,'passed':True})
        report.update(state='checked',passed=True,sources_sha256=sources,environments=184,distinct_original_inputs=88,batch_sizes=[4,16],independent_original_c_verified=True,maximum_state_error=maxstate,maximum_fk_error=maxfk,scope='Actual batched implicit solve to integration and FK, fixture mass/moment/forces; not complete dynamics or continuous physical trajectories')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_IMPLICIT_HANDOFF_AUDIT_PASS',maxstate,maxfk,flush=True)

if __name__=='__main__':{'native':native,'audit':audit}[sys.argv[1]]()
