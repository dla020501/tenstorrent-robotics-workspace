"""Direct native geometry bridge, independently audited with original C CCD."""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import sys
import numpy as np

from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-box-scene-v1'


def sources():
    from .mujoco_nativeccd_box_device import checked_native,sources as detector_sources,directory as detector_directory
    checked_native();d=detector_directory()
    files=[Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_box_runtime.py',ROOT/'tt_isaac/kernels/mujoco_nativeccd_box_geometry_reader.cpp',
        DATA/'decplm/pipeline/flat2d/kinematics/graph_0/main.py',DATA/'decplm/pipeline/flat2d/export-contract.json',
        *[d/n for n in ('native.json','device-contract.json','reference.json','geometry.npz')]]
    return {**detector_sources(),**{str(p):digest(p) for p in files}}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C3.3.2 required')
    source_hashes=sources();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve CCD scene contract')
    from .mujoco_nativeccd_box_device import directory as detector_directory
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    if m.opt.enableflags or m.opt.disableflags or m.opt.ccd_iterations!=50 or m.opt.ccd_tolerance!=1e-6:
        raise ValueError('Preserve original single-contact native CCD mode')
    with np.load(detector_directory()/'geometry.npz') as a:packed=a['packed'].copy();pairs=a['pairs'].copy()
    for i,(first,second) in enumerate(pairs):
        desc=packed[i,2:10].view('int32');stop=16+3*int(desc[2:4].sum())+int(desc[4:6].sum())
        if stop>8176:raise ValueError('Original unabridged vertices/graph overlap constants')
        constants=np.r_[m.geom_size[[first,second]].astype('float32').astype('float64').ravel(),0.,m.opt.ccd_tolerance]
        packed[i,8176:]=constants.view('uint32')
    np.savez(folder/'metadata.npz',packed=packed,pairs=pairs)
    group_specs=[('g15',0,104,4),('g21',104,132,4)];cases=[];recorded={}
    def add(group,start,stop,slots,kind,file,**values):
        recorded[str(file)]=digest(file);index=len(cases);name=f'input-{index}.npz';np.savez(folder/name,**values)
        cases.append(dict(case=index,group=group,start=start,stop=stop,slots=slots,kind=kind,file=name))
    for group,start,stop,slots in group_specs:
        for index in range(3):
            file=DATA/f'decplm/contacts/{group}/input-{index}.npz'
            with np.load(file) as a:add(group,start,stop,slots,'boundary-'+str(index),file,position=a['position'].copy(),rotation=a['rotation'].copy())
        for index in (768,772,775,776,777,784,800,840,853,854,855,859,864,865):
            file=DATA/'decplm/rollouts/mujoco-policy-g29-215592abadef428e/physics'/f'step-{index:05d}.npz'
            with np.load(file) as a:add(group,start,stop,slots,'recorded-native-'+str(index),file,position=a['after_geom_xpos'].copy(),rotation=a['after_geom_xmat'].copy())
        for index in range(15,20):
            file=DATA/'decplm/mujoco-adaptive/cbox-scene-v1'/f'input-{index}.npz'
            with np.load(file) as a:add(group,start,stop,slots,'native-kinematics',file,qpos=a['qpos'].copy())
    c=dict(passed=True,cases=cases,sources_sha256=source_hashes,recorded_sources_sha256=recorded,
        files_sha256={p.name:digest(p) for p in folder.glob('*.npz')},pairs=132,pair_cases=2904,
        original_mesh_vertices_and_graph=True,max_contacts=1,physics_cpu_fallback=False,task_success=False,
        scope='Original g15/g21 box/mesh geometry bridge, including five actual native kinematics cases per group; independent C audit required',checked_at=now())
    write_json(folder/'contract.json',c);print('NATIVECCD_SCENE_PREPARED',len(cases),2904,flush=True);return c


def checked():
    folder=directory();c=read_json(folder/'contract.json',{})
    if not c.get('passed') or len(c.get('cases',[]))!=44 or c.get('sources_sha256')!=sources():raise ValueError('Require current complete CCD geometry contract')
    for p,sha in c['recorded_sources_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Recorded native geometry changed')
    for name,sha in c['files_sha256'].items():
        if Path(name).name!=name or not (folder/name).is_file() or digest(folder/name)!=sha:raise ValueError('CCD geometry fixture changed')
    return c


def native():
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve CCD geometry physical attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',pid=os.getpid(),passed=False,cases=[],contract_sha256=digest(folder/'contract.json'),
        physics_cpu_fallback=False,task_success=False,full_physics_integration_verified=False,started_at=now())
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            torch.set_num_threads(1)
            from .decplm_world import Program
            from .generated_runtime import device_only
            from .mujoco_nativeccd_box_runtime import DeviceConvexContacts
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            kinematics=Program(DATA/'decplm/pipeline/flat2d/kinematics/graph_0',utils)
            info=next(v for v in read_json(DATA/'decplm/pipeline/flat2d/export-contract.json')['stages'] if v['name']=='kinematics')
            for i in range(3):
                prior=read_json(DATA/f'decplm/pipeline/flat2d/native-case{i}.json')
                if not prior.get('passed') or next(v for v in prior['stages'] if v['name']=='kinematics')['graph_sha256']!=kinematics.graph_sha256:
                    raise ValueError('Native kinematics proof changed')
            def upload(x):return ttnn.from_torch(torch.from_numpy(np.asarray(x,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            with np.load(folder/'metadata.npz') as a:metadata=a['packed'].copy()
            detectors={}
            for case in c['cases']:
                group=case['group']
                if group not in detectors:detectors[group]=DeviceConvexContacts(device,utils,metadata[case['start']:case['stop']],case['slots'])
                detector=detectors[group]
                with np.load(folder/case['file']) as a:inputs={k:a[k].copy() for k in a.files}
                if case['kind']=='native-kinematics':
                    qpos=upload(inputs['qpos'])
                    with device_only(utils):result=kinematics([qpos])
                    values=dict(zip(info['output_names'],result));position,rotation=values['geom_xpos'],values['geom_xmat']
                else:position,rotation=upload(inputs['position']),upload(inputs['rotation'])
                # Native kinematics is connected directly; no host geometry bridge.
                with device_only(utils):output=detector(position,rotation)
                ttnn.synchronize_device(device)
                actual={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(('dist','pos','frame'),output)}
                actual.update(position=ttnn.to_torch(position).numpy().copy(),rotation=ttnn.to_torch(rotation).numpy().copy(),counts=ttnn.to_torch(detector.outputs[3]).numpy().copy())
                file=folder/f"actual-{case['case']}.npz";np.savez(file,**actual)
                row=dict(**case,output_file=file.name,output_sha256=digest(file),direct_device_geometry=True)
                report['cases'].append(row);report['state']='running';write_json(path,report)
                print('NATIVECCD_SCENE_NATIVE',case['case'],group,case['kind'],int(actual['counts'][:,0].max()),flush=True)
            report.update(state='awaiting-independent-cpu-audit',native_outputs_recorded=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C3.3.2 required')
    c=checked();folder=directory();n=read_json(folder/'native.json',{});path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve CCD geometry audit')
    if n.get('state')!='awaiting-independent-cpu-audit' or n.get('contract_sha256')!=digest(folder/'contract.json') \
            or [r['case'] for r in n.get('cases',[])]!=[r['case'] for r in c['cases']]:raise ValueError('Require every native geometry output')
    from .mujoco_nativeccd_reference import build_library
    _,_,oracle=build_library(folder);scalar=ctypes.POINTER(ctypes.c_double)
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');data=mujoco.MjData(model)
    with np.load(folder/'metadata.npz') as a:pairs=a['pairs'].copy()
    report=dict(state='running',passed=False,cases=[],contract_sha256=digest(folder/'contract.json'),native_sha256=digest(folder/'native.json'),
        physics_cpu_fallback=False,full_physics_integration_verified=False,task_success=False,
        oracle_sha256=digest(folder/'oracle.so'),oracle_source_sha256=digest(folder/'oracle.c'))
    try:
        for row in n['cases']:
            file=folder/row['output_file']
            if not file.is_file() or digest(file)!=row['output_sha256']:raise ValueError('Native CCD geometry output changed')
            with np.load(file) as a:actual={k:a[k].copy() for k in a.files}
            data.geom_xpos[:]=actual['position'];data.geom_xmat[:]=actual['rotation'].reshape(-1,9)
            selected=pairs[row['start']:row['stop']];slots=row['slots']
            dist=np.ones((len(selected),slots),dtype='float32');pos=np.zeros((len(selected),slots,3),dtype='float32')
            frame=np.broadcast_to(np.eye(3,dtype='float32'),(len(selected),slots,3,3)).copy();counts=[]
            for i,(first,second) in enumerate(selected):
                ref=np.full((50,13),np.nan);count=oracle(model._address,data._address,int(first),int(second),ref.ctypes.data_as(scalar))
                if count not in (0,1):raise ValueError('Original single-contact mode changed')
                counts.append(count)
                if count:dist[i,0]=ref[0,0];pos[i,0]=ref[0,1:4];frame[i,0]=ref[0,4:].reshape(3,3)
            expected=dict(dist=dist.reshape(-1),pos=pos.reshape(-1,3),frame=frame.reshape(-1,3,3));errors={}
            for key,value in expected.items():
                errors[key]=float(abs(actual[key]-value).max());np.testing.assert_allclose(actual[key],value,rtol=1e-6,atol=2e-7)
            np.testing.assert_array_equal(actual['counts'][:,0],counts);np.testing.assert_array_equal(actual['counts'][:,1],0)
            audit_row=dict(case=row['case'],group=row['group'],kind=row['kind'],pairs=len(selected),passed=True,errors=errors,
                contacts=sum(counts),maximum_contacts=max(counts),output_file=file.name,output_sha256=digest(file),direct_device_geometry=True)
            report['cases'].append(audit_row);write_json(path,report)
        report.update(state='checked',passed=True,native_geometry_verified=True,pair_cases=sum(r['pairs'] for r in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('NATIVECCD_SCENE_AUDIT',len(report['cases']),report['pair_cases'],flush=True);return report


def checked_native():
    checked();folder=directory();a=read_json(folder/'audit.json',{})
    if not a.get('passed') or not a.get('native_geometry_verified') or len(a.get('cases',[]))!=44 or a.get('pair_cases')!=2904 \
            or a.get('contract_sha256')!=digest(folder/'contract.json') or a.get('native_sha256')!=digest(folder/'native.json') \
            or not all(r.get('passed') and r.get('direct_device_geometry') for r in a['cases']):raise ValueError('Require complete direct geometry / original C audit')
    for r in a['cases']:
        if Path(r['output_file']).name!=r['output_file'] or digest(folder/r['output_file'])!=r['output_sha256']:raise ValueError('Native CCD geometry artifact changed')
    return a


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','native','audit','check']);args=p.parse_args()
    {'prepare':prepare,'native':native,'audit':audit,'check':checked_native}[args.mode]()
