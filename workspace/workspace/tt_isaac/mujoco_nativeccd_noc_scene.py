"""Isolated raw-DRAM CAD CCD scene bridge; no existing live world is changed."""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import sys
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_nativeccd_noc_device import checked as checked_detector,sources as detector_sources
from .mujoco_nativeccd_noc_reference import directory as detector_directory

GROUPS=[('g26',0,30,4),('g27',30,56,4),('g137',56,59,4)]
ACTUAL_STEPS=(776,853,864,880,900,960,1000,1080,1200,1280,1360,1440,1520,1600)


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-noc-scene-v1'


def sources():
    checked_detector();detector=detector_directory()
    files=[Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_noc_runtime.py',detector/'device-contract.json',detector/'audit.json',detector/'reference.json',
        DATA/'decplm/pipeline/flat2d/kinematics/graph_0/main.py',DATA/'decplm/pipeline/flat2d/export-contract.json',
        *[DATA/f'decplm/pipeline/flat2d/native-case{i}.json' for i in range(3)]]
    return {**detector_sources(),**{str(p):digest(p) for p in files}}


def prepare():
    hashes=sources();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve raw CAD scene contract')
    with np.load(detector_directory()/'geometry.npz') as a:packed=a['packed'].copy();pairs=a['pairs'].copy()
    np.savez(folder/'metadata.npz',packed=packed,pairs=pairs)
    cases=[];recorded={}
    def add(group,start,stop,slots,kind,file,**values):
        recorded[str(file)]=digest(file);index=len(cases);name=f'input-{index}.npz';np.savez(folder/name,**values)
        cases.append(dict(case=index,group=group,start=start,stop=stop,slots=slots,kind=kind,file=name))
    for group,start,stop,slots in GROUPS:
        for i in range(3):
            file=DATA/f'decplm/contacts/{group}/input-{i}.npz'
            with np.load(file) as a:add(group,start,stop,slots,f'boundary-{i}',file,position=a['position'].copy(),rotation=a['rotation'].copy())
        for i in ACTUAL_STEPS:
            file=DATA/'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{i:05d}.npz'
            with np.load(file) as a:add(group,start,stop,slots,f'actual-native-{i}',file,position=a['after_geom_xpos'].copy(),rotation=a['after_geom_xmat'].copy())
        for i in range(15,20):
            file=DATA/'decplm/mujoco-adaptive/cbox-scene-v1'/f'input-{i}.npz'
            with np.load(file) as a:add(group,start,stop,slots,'native-kinematics',file,qpos=a['qpos'].copy())
    contract=dict(passed=True,cases=cases,sources_sha256=hashes,recorded_sources_sha256=recorded,
        files_sha256={p.name:digest(p) for p in folder.glob('*.npz')},pairs=59,pair_cases=1298,
        all_original_raw_vertices_and_indices=True,max_contacts=1,native_verified=False,connected_physics_verified=False,
        physics_cpu_fallback=False,task_success=False,scope='Prepared direct native geometry fixtures for3original CAD groups; requires completed detector proof, physical bridge and independent C audit',checked_at=now())
    write_json(folder/'contract.json',contract);print('NOC_SCENE_PREPARED',len(cases),1298,flush=True);return contract


def checked():
    folder=directory();c=read_json(folder/'contract.json',{})
    if not c.get('passed') or len(c.get('cases',[]))!=66 or c.get('pairs')!=59 or c.get('pair_cases')!=1298 \
            or c.get('sources_sha256')!=sources() or not closed(c.get('recorded_sources_sha256')) \
            or not closed({str(folder/n):sha for n,sha in c.get('files_sha256',{}).items()}):raise ValueError('Complete current NoC scene preparation required')
    return c


def require_detector():
    checked_detector()
    from .mujoco_nativeccd_noc_status import status
    if not status(detector_directory(),True)['native_verified']:raise ValueError('Require completed physical1633-case raw NoC detector proof')


def native():
    c=checked();require_detector();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical raw CAD scene attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',pid=os.getpid(),passed=False,cases=[],contract_sha256=digest(folder/'contract.json'),
        detector_native_sha256=digest(detector_directory()/'native.json'),physics_cpu_fallback=False,
        connected_physics_verified=False,task_success=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .decplm_world import Program
            from .generated_runtime import device_only
            from .mujoco_nativeccd_noc_runtime import DeviceConvexContacts
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole required')
            kinematics=Program(DATA/'decplm/pipeline/flat2d/kinematics/graph_0',utils)
            info=next(v for v in read_json(DATA/'decplm/pipeline/flat2d/export-contract.json')['stages'] if v['name']=='kinematics')
            for i in range(3):
                prior=read_json(DATA/f'decplm/pipeline/flat2d/native-case{i}.json')
                if not prior.get('passed') or next(v for v in prior['stages'] if v['name']=='kinematics')['graph_sha256']!=kinematics.graph_sha256:
                    raise ValueError('Kinematics proof changed')
            with np.load(folder/'metadata.npz') as a:metadata=a['packed'].copy()
            with np.load(detector_directory()/'geometry.npz') as a:vertices=a['vertices'].copy()
            raw=ttnn.from_torch(torch.from_numpy(vertices.copy().view('uint32')),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            detectors={group:DeviceConvexContacts(device,utils,metadata[start:stop],vertices,slots,raw) for group,start,stop,slots in GROUPS}
            def upload(x):return ttnn.from_torch(torch.from_numpy(np.asarray(x,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for case in c['cases']:
                detector=detectors[case['group']]
                with np.load(folder/case['file']) as a:inputs={k:a[k].copy() for k in a.files}
                if case['kind']=='native-kinematics':
                    qpos=upload(inputs['qpos'])
                    with device_only(utils):values=dict(zip(info['output_names'],kinematics([qpos])))
                    position,rotation=values['geom_xpos'],values['geom_xmat']
                else:position,rotation=upload(inputs['position']),upload(inputs['rotation'])
                with device_only(utils):output=detector(position,rotation)
                ttnn.synchronize_device(device)
                actual={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(('dist','pos','frame'),output)}
                actual.update(position=ttnn.to_torch(position).numpy().copy(),rotation=ttnn.to_torch(rotation).numpy().copy(),counts=ttnn.to_torch(detector.outputs[3]).numpy().copy())
                file=folder/f"actual-{case['case']}.npz";np.savez(file,**actual)
                report['cases'].append(dict(**case,output_file=file.name,output_sha256=digest(file),direct_device_geometry=True))
                report['state']='running';write_json(path,report);print('NOC_SCENE_NATIVE',case['case'],case['group'],case['kind'],flush=True)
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
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent original C required')
    c=checked();require_detector();folder=directory();n=read_json(folder/'native.json',{});path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve raw CAD scene audit')
    if n.get('state')!='awaiting-independent-cpu-audit' or n.get('contract_sha256')!=digest(folder/'contract.json') \
            or n.get('detector_native_sha256')!=digest(detector_directory()/'native.json') \
            or [r['case'] for r in n.get('cases',[])]!=[r['case'] for r in c['cases']]:raise ValueError('All physical CAD bridge records required')
    scalar=ctypes.POINTER(ctypes.c_double);oracle=ctypes.CDLL(str(detector_directory()/'oracle.so')).oracle
    oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');data=mujoco.MjData(model)
    with np.load(folder/'metadata.npz') as a:pairs=a['pairs'].copy()
    report=dict(state='running',passed=False,cases=[],contract_sha256=digest(folder/'contract.json'),native_sha256=digest(folder/'native.json'),
        auditor_sha256=digest(__file__),physics_cpu_fallback=False,connected_physics_verified=False,task_success=False)
    try:
        for row in n['cases']:
            file=folder/row['output_file']
            if not file.is_file() or digest(file)!=row['output_sha256']:raise ValueError('Raw physical CAD output changed')
            with np.load(file) as a:actual={k:a[k].copy() for k in a.files}
            data.geom_xpos[:]=actual['position'];data.geom_xmat[:]=actual['rotation'].reshape(-1,9)
            selected=pairs[row['start']:row['stop']];slots=row['slots'];counts=[]
            dist=np.ones((len(selected),slots),dtype='float32');pos=np.zeros((len(selected),slots,3),dtype='float32')
            frame=np.broadcast_to(np.eye(3,dtype='float32'),(len(selected),slots,3,3)).copy()
            for i,(first,second) in enumerate(selected):
                ref=np.full((50,13),np.nan);count=oracle(model._address,data._address,int(first),int(second),ref.ctypes.data_as(scalar));counts.append(count)
                if count not in (0,1):raise ValueError('Original single contact CCD mode changed')
                if count:dist[i,0]=ref[0,0];pos[i,0]=ref[0,1:4];frame[i,0]=ref[0,4:].reshape(3,3)
            expected=dict(dist=dist.reshape(-1),pos=pos.reshape(-1,3),frame=frame.reshape(-1,3,3));errors={}
            for key,value in expected.items():
                errors[key]=float(abs(actual[key]-value).max());np.testing.assert_allclose(actual[key],value,rtol=1e-6,atol=2e-7)
            np.testing.assert_array_equal(actual['counts'][:,0],counts);np.testing.assert_array_equal(actual['counts'][:,1],0);np.testing.assert_array_equal(actual['counts'][:,9],0)
            report['cases'].append(dict(case=row['case'],group=row['group'],kind=row['kind'],pairs=len(selected),passed=True,errors=errors,
                contacts=sum(counts),output_file=file.name,output_sha256=digest(file),direct_device_geometry=True))
            write_json(path,report)
        report.update(state='checked',passed=True,native_geometry_verified=True,pair_cases=sum(row['pairs'] for row in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('NOC_SCENE_AUDIT',len(report['cases']),report['pair_cases'],flush=True);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','native','audit']);args=p.parse_args()
    {'prepare':prepare,'native':native,'audit':audit}[args.mode]()
