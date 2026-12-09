"""Exact C geometry for ten remaining legacy SAT mesh collision providers."""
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
from .mujoco_nativeccd_noc_reference import directory as detector_directory
from .mujoco_nativeccd_noc_scene import require_detector, sources as original_sources

GROUPS=[]
_cursor=0
for _name,_pairs in [('g16',28),('g17',112),('g18',112),('g20',84),('g22',28),('g23',28),('g24',30),('g25',30),('g107',3),('g138',3)]:
    GROUPS.append((_name,_cursor,_cursor+_pairs,4));_cursor+=_pairs


def directory():return DATA/'decplm/mujoco-adaptive/cad-legacy-scene-v1'


def sources():
    require_detector()
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_noc_scene.py',detector_directory()/'geometry.npz',
        detector_directory()/'native.json',detector_directory()/'oracle.so']
    return {**original_sources(),**{str(p):digest(p) for p in paths}}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    hashes=sources();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve legacy CAD geometry reference')
    root=DATA/'decplm';schema=read_json(root/'runtime/schema.json');model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    model.geom_size[:]=model.geom_size.astype('float32').astype('float64')
    with np.load(root/'runtime/initial.npz') as a:all_geom=a[str(schema['names']['contact.geom'])].copy()
    packed=[];pairs=[]
    for name,start,stop,slots in GROUPS:
        group=next(g for g in schema['groups'] if g['id']==name)
        if group['pair_count']!=stop-start or group['slots_per_pair']!=slots:raise ValueError('Every original legacy pair/slot required')
        for first,second in all_geom[group['contact_start']:group['contact_stop']:slots]:
            first,second=int(first),int(second);counts=[];graphs=[];starts=[]
            for geom in (first,second):
                if model.geom_type[geom]==6:counts.append(0);graphs.append(np.empty(0,dtype='int32'));starts.append(0);continue
                if model.geom_type[geom]!=7:raise ValueError('Exact legacy box/mesh and mesh/mesh only')
                mesh=int(model.geom_dataid[geom]);starts.append(int(model.mesh_vertadr[mesh]));counts.append(int(model.mesh_vertnum[mesh]))
                begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph)
                if begin<0 or end<=begin:raise ValueError('Complete original hillclimb graph required')
                graphs.append(model.mesh_graph[begin:end].astype('int32'))
            graph=np.concatenate(graphs);desc=np.array([model.geom_type[first],model.geom_type[second],*counts,len(graphs[0]),len(graphs[1]),50,0],dtype='int32')
            if len(graph)+16>8176:raise ValueError('Complete graph must fit proven metadata ABI')
            packet=np.zeros(8192,dtype='uint32');packet[:2]=[first,second];packet[2:10]=desc.view('uint32');packet[10:12]=starts;packet[16:16+len(graph)]=graph.view('uint32')
            packet[8176:]=np.r_[model.geom_size[[first,second]].ravel(),0.,model.opt.ccd_tolerance].view('uint32')
            packed.append(packet);pairs.append([first,second])
    np.savez(folder/'metadata.npz',packed=np.asarray(packed),pairs=np.asarray(pairs))
    fixtures=[];recorded={};cases=[]
    def add(kind,file,**values):
        recorded[str(file)]=digest(file);name=f'input-{len(fixtures)}.npz';np.savez(folder/name,**values);fixtures.append(dict(kind=kind,file=name))
    for step in (464,532,548,776,864,1080,1600,2000):
        file=root/'rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz'
        with np.load(file) as a:add(f'actual-native-{step}',file,position=a['after_geom_xpos'].copy(),rotation=a['after_geom_xmat'].copy())
    file=root/'mujoco-adaptive/cad-coverage-v1/continuations.npz'
    with np.load(file) as a:
        for seed in range(4):
            for step in (0,8,16,24,32,48,63):add(f'cpu-continuation-{seed}-{step}',file,position=a['geom_xpos'][seed,step].copy(),rotation=a['geom_xmat'][seed,step].copy())
    for step in (42,43,44):
        file=root/'mujoco-adaptive/cad-connected-v2'/f'continuation-0-{step:03d}.npz'
        with np.load(file) as a:add(f'actual-native-failure-{step}',file,position=a['geom_xpos'].copy(),rotation=a['geom_xmat'].copy())
    for index in range(15,20):
        file=root/'mujoco-adaptive/cbox-scene-v1'/f'input-{index}.npz'
        with np.load(file) as a:add('native-kinematics',file,qpos=a['qpos'].copy())
    scalar=ctypes.POINTER(ctypes.c_double);oracle=ctypes.CDLL(str(detector_directory()/'oracle.so')).oracle
    oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int;data=mujoco.MjData(model)
    for group,start,stop,slots in GROUPS:
        for fixture in fixtures:cases.append(dict(case=len(cases),group=group,start=start,stop=stop,slots=slots,**fixture))
        first,second=pairs[start];position=np.zeros((118,3));rotation=np.broadcast_to(np.eye(3),(118,3,3)).copy()
        data.geom_xmat[:]=rotation.reshape(-1,9);direction=np.array([1.,.31,.17]);direction/=np.linalg.norm(direction);found=False
        for fraction in (.75,.5,.25,0.,-.25):
            position[second]=direction*fraction*(model.geom_rbound[first]+model.geom_rbound[second]);data.geom_xpos[:]=position
            output=np.full((50,13),np.nan);count=oracle(model._address,data._address,first,second,output.ctypes.data_as(scalar))
            if count==1:found=True;break
        if not found:raise ValueError('Each legacy group requires an explicit original-C loaded witness: '+group)
        name=f'loaded-{group}.npz';np.savez(folder/name,position=position,rotation=rotation)
        cases.append(dict(case=len(cases),group=group,start=start,stop=stop,slots=slots,kind='static-loaded-contact',file=name))
    if len(fixtures)!=44 or len(cases)!=450 or len(pairs)!=458:raise ValueError('Complete ten-group legacy geometry scope required')
    c=dict(passed=True,cases=cases,sources_sha256=hashes,recorded_sources_sha256=recorded,files_sha256={p.name:digest(p) for p in folder.glob('*.npz')},
        pairs=458,pair_cases=20610,groups=[g[0] for g in GROUPS],native_verified=False,connected_physics_verified=False,task_success=False,
        scope='Ten remaining legacy SAT mesh groups; original C single-contact CCD;44real/continued/direct-FK inputs and one static loaded witness per group',checked_at=now())
    write_json(folder/'contract.json',c);print('LEGACY_CAD_PREPARED',len(cases),20610,flush=True);return c


def checked():
    folder=directory();c=read_json(folder/'contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources() or len(c.get('cases',[]))!=450 or c.get('pairs')!=458 or c.get('pair_cases')!=20610 \
        or not closed(c.get('recorded_sources_sha256')) or not closed({str(folder/n):sha for n,sha in c.get('files_sha256',{}).items()}):
        raise ValueError('Current complete legacy CAD geometry reference required')
    return c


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
                report['state']='running';write_json(path,report);print('LEGACY_CAD_NATIVE',case['case'],case['group'],case['kind'],flush=True)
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
    print('LEGACY_CAD_AUDIT',len(report['cases']),report['pair_cases'],flush=True);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','native','audit']);args=p.parse_args()
    {'prepare':prepare,'native':native,'audit':audit}[args.mode]()
