"""Direct device geometry proof for every newly required CAD/plane group."""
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
from .mujoco_cad_runtime import KERNELS


def directory():return DATA/'decplm/mujoco-adaptive/cad-extended-scene-v1'


def profile(family):return DATA/'decplm/mujoco-adaptive'/('cplanemesh-v1' if family=='plane' else 'cad-additional-v1')


def require_detectors():
    from .mujoco_cad_extended_status import detector
    for family in ('plane','additional'):
        if not detector(profile(family),family=='plane')['native_verified']:raise ValueError('Complete current physical CAD detectors required before geometry execution')


def sources():
    require_detectors();paths=[Path(__file__),ROOT/'tt_isaac/mujoco_cad_runtime.py',ROOT/'tt_isaac/mujoco_nativeccd_noc_runtime.py',
        DATA/'decplm/pipeline/flat2d/kinematics/graph_0/main.py',DATA/'decplm/pipeline/flat2d/export-contract.json',
        *[DATA/f'decplm/pipeline/flat2d/native-case{i}.json' for i in range(3)],*[ROOT/'tt_isaac/kernels'/name for name in KERNELS.values()]]
    result={str(p):digest(p) for p in paths}
    for family in ('plane','additional'):
        folder=profile(family);name='fixture-contract.json' if family=='plane' else 'device-contract.json'
        c=read_json(folder/name);result.update(c['sources_sha256']);result.update(c['header_dependencies_sha256'])
        for filename in ('reference.json','audit.json',name,'native.json','geometry.npz','oracle.so'):result[str(folder/filename)]=digest(folder/filename)
        if family=='plane':
            c=read_json(folder/'device-contract.json');result.update(c['sources_sha256'])
            result[str(folder/'device-contract.json')]=digest(folder/'device-contract.json')
    return result


def prepare():
    hashes=sources();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve extended CAD geometry contract')
    schema=read_json(DATA/'decplm/runtime/schema.json');groups=[];cases=[];recorded={};fixtures=[]
    # All kernels receive the same immutable original vertex table.
    original_vertices=None
    for family in ('plane','additional'):
        source=profile(family);r=read_json(source/'reference.json')
        with np.load(source/'geometry.npz') as a:packed=a['packed'].copy();vertices=a['vertices'].copy();pairs=a['pairs'].copy()
        if original_vertices is None:original_vertices=vertices
        else:np.testing.assert_array_equal(original_vertices,vertices)
        np.savez(folder/(family+'-metadata.npz'),packed=packed,pairs=pairs)
        cursor=0
        for identifier in sorted(r['groups'],key=lambda value:int(value[1:])):
            group=next(g for g in schema['groups'] if g['id']==identifier);start=cursor;cursor+=group['pair_count']
            np.testing.assert_array_equal(packed[start:cursor,:2],pairs[start:cursor])
            groups.append(dict(family=family,group=identifier,start=start,stop=cursor,slots=group['slots_per_pair']))
        if cursor!=len(packed):raise ValueError('Every original CAD pair must have a group')
    def fixture(kind,source,**values):
        recorded[str(source)]=digest(source);name=f'input-{len(fixtures)}.npz';np.savez(folder/name,**values);fixtures.append(dict(kind=kind,file=name))
    for step in (464,532,548,776,864,1080,1600,2000):
        source=DATA/'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz'
        with np.load(source) as a:fixture(f'actual-native-{step}',source,position=a['after_geom_xpos'].copy(),rotation=a['after_geom_xmat'].copy())
    source=DATA/'decplm/mujoco-adaptive/cad-coverage-v1/continuations.npz'
    with np.load(source) as a:
        for seed in range(4):
            for step in (0,8,16,24,32,48,63):fixture(f'cpu-continuation-{seed}-{step}',source,position=a['geom_xpos'][seed,step].copy(),rotation=a['geom_xmat'][seed,step].copy())
    for case in range(15,20):
        source=DATA/f'decplm/mujoco-adaptive/cbox-scene-v1/input-{case}.npz'
        with np.load(source) as a:fixture('native-kinematics',source,qpos=a['qpos'].copy())
    for group in groups:
        for item in fixtures:cases.append(dict(case=len(cases),**group,**item))
        # A static input exercises contact production in the exact group,
        # without claiming a physically integrated pose or task trajectory.
        family=group['family'];source=profile(family)/'all-cases.npz';r=read_json(profile(family)/'reference.json')
        row=next(row for row in r['cases'] if row['group']==group['group'] and row['expected_contacts']==(3 if family=='plane' else 1))
        with np.load(source) as a:x=a['inputs'][row['case']].copy()
        with np.load(profile(family)/'geometry.npz') as a:pair=a['pairs'][row['pair_index']].copy()
        position=np.zeros((118,3));rotation=np.broadcast_to(np.eye(3),(118,3,3)).copy()
        for j,g in enumerate(pair):position[g]=x[j*15:j*15+3];rotation[g]=x[j*15+3:j*15+12].reshape(3,3)
        recorded[str(source)]=digest(source);name=f"loaded-{group['group']}.npz";np.savez(folder/name,position=position,rotation=rotation)
        cases.append(dict(case=len(cases),**group,kind='static-loaded-contact',file=name))
    if len(groups)!=24 or len(cases)!=1008 or sum(row['stop']-row['start'] for row in cases)!=17850:raise ValueError('Complete24-group direct geometry scope required')
    c=dict(passed=True,cases=cases,groups=groups,pairs=425,pair_cases=17850,sources_sha256=hashes,recorded_sources_sha256=recorded,
        files_sha256={p.name:digest(p) for p in folder.glob('*.npz')},native_verified=False,connected_physics_verified=False,task_success=False,
        scope='All24additional plane/CAD groups;41actual/continued/direct-FK inputs plus one static loaded input per group; device execution and C audit separate',checked_at=now())
    write_json(folder/'contract.json',c);print('CAD_GEOMETRY_PREPARED',len(cases),c['pair_cases'],flush=True);return c


def checked():
    folder=directory();c=read_json(folder/'contract.json',{})
    if not c.get('passed') or len(c.get('cases',[]))!=1008 or c.get('pair_cases')!=17850 or c.get('sources_sha256')!=sources() \
            or not closed(c.get('recorded_sources_sha256')) or not closed({str(folder/n):sha for n,sha in c.get('files_sha256',{}).items()}):
        raise ValueError('Complete current extended CAD geometry preparation required')
    return c


def native():
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve extended geometry physical attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',pid=os.getpid(),passed=False,cases=[],contract_sha256=digest(folder/'contract.json'),physics_cpu_fallback=False,
        connected_physics_verified=False,task_success=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .decplm_world import Program
            from .generated_runtime import device_only
            from .mujoco_cad_runtime import DeviceContacts
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole required')
            kinematics=Program(DATA/'decplm/pipeline/flat2d/kinematics/graph_0',utils)
            info=next(v for v in read_json(DATA/'decplm/pipeline/flat2d/export-contract.json')['stages'] if v['name']=='kinematics')
            for i in range(3):
                r=read_json(DATA/f'decplm/pipeline/flat2d/native-case{i}.json')
                if not r.get('passed') or next(v for v in r['stages'] if v['name']=='kinematics')['graph_sha256']!=kinematics.graph_sha256:raise ValueError('Kinematics proof stale')
            with np.load(profile('plane')/'geometry.npz') as a:vertices=a['vertices'].copy()
            raw=ttnn.from_torch(torch.from_numpy(vertices.view('uint32').copy()),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            detectors={};metadata={}
            for family in ('plane','additional'):
                with np.load(folder/(family+'-metadata.npz')) as a:metadata[family]=a['packed'].copy()
            for g in c['groups']:detectors[g['group']]=DeviceContacts(device,utils,metadata[g['family']][g['start']:g['stop']],vertices,g['slots'],g['family'],raw)
            def upload(x):return ttnn.from_torch(torch.from_numpy(np.asarray(x,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            cached_fk={}
            for case in c['cases']:
                with np.load(folder/case['file']) as a:values={k:a[k].copy() for k in a.files}
                if case['kind']=='native-kinematics':
                    if case['file'] not in cached_fk:
                        qpos=upload(values['qpos'])
                        with device_only(utils):fields=dict(zip(info['output_names'],kinematics([qpos])))
                        cached_fk[case['file']]=(fields['geom_xpos'],fields['geom_xmat'])
                    position,rotation=cached_fk[case['file']]
                else:position,rotation=upload(values['position']),upload(values['rotation'])
                detector=detectors[case['group']]
                with device_only(utils):out=detector(position,rotation)
                ttnn.synchronize_device(device)
                actual={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(('dist','pos','frame'),out)}
                actual.update(position=ttnn.to_torch(position).numpy().copy(),rotation=ttnn.to_torch(rotation).numpy().copy(),counts=ttnn.to_torch(detector.outputs[3]).numpy().copy())
                file=folder/f"actual-{case['case']}.npz";np.savez(file,**actual)
                report['cases'].append(dict(**case,output_file=file.name,output_sha256=digest(file),direct_device_geometry=True));report['state']='running';write_json(path,report)
                if case['case']%42==0:print('CAD_GEOMETRY_NATIVE',case['case'],case['group'],flush=True)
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
    c=checked();folder=directory();n=read_json(folder/'native.json',{});path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve extended geometry audit')
    if n.get('state')!='awaiting-independent-cpu-audit' or n.get('contract_sha256')!=digest(folder/'contract.json') \
            or [r['case'] for r in n.get('cases',[])]!=list(range(1008)):raise ValueError('All actual extended geometry records required')
    scalar=ctypes.POINTER(ctypes.c_double);oracles={}
    for family,symbol in [('plane','plane_oracle'),('additional','cad_oracle')]:
        f=getattr(ctypes.CDLL(str(profile(family)/'oracle.so')),symbol);f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];f.restype=ctypes.c_int;oracles[family]=f
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');data=mujoco.MjData(model);pairs={}
    for family in ('plane','additional'):
        with np.load(folder/(family+'-metadata.npz')) as a:pairs[family]=a['pairs'].copy()
    report=dict(state='running',passed=False,cases=[],contract_sha256=digest(folder/'contract.json'),native_sha256=digest(folder/'native.json'),auditor_sha256=digest(__file__),
        connected_physics_verified=False,task_success=False)
    try:
        for row in n['cases']:
            file=folder/row['output_file']
            if not file.is_file() or digest(file)!=row['output_sha256']:raise ValueError('Actual geometry record changed')
            with np.load(file) as a:actual={k:a[k].copy() for k in a.files}
            data.geom_xpos[:]=actual['position'];data.geom_xmat[:]=actual['rotation'].reshape(-1,9);selected=pairs[row['family']][row['start']:row['stop']];slots=row['slots'];counts=[]
            dist=np.ones((len(selected),slots),dtype='float32');pos=np.zeros((len(selected),slots,3),dtype='float32');frame=np.broadcast_to(np.eye(3,dtype='float32'),(len(selected),slots,3,3)).copy()
            for i,(first,second) in enumerate(selected):
                ref=np.full((50,13),np.nan);count=oracles[row['family']](model._address,data._address,int(first),int(second),ref.ctypes.data_as(scalar));counts.append(count)
                if not 0<=count<=(3 if row['family']=='plane' else 1):raise ValueError('Original contact capacity changed')
                if count:dist[i,:count]=ref[:count,0];pos[i,:count]=ref[:count,1:4];frame[i,:count]=ref[:count,4:].reshape(count,3,3)
            expected=dict(dist=dist.reshape(-1),pos=pos.reshape(-1,3),frame=frame.reshape(-1,3,3));errors={}
            for key,value in expected.items():errors[key]=float(abs(actual[key]-value).max());np.testing.assert_allclose(actual[key],value,rtol=1e-6,atol=2e-7)
            np.testing.assert_array_equal(actual['counts'][:,0],counts);np.testing.assert_array_equal(actual['counts'][:,1],0);np.testing.assert_array_equal(actual['counts'][:,9],0)
            report['cases'].append(dict(case=row['case'],group=row['group'],kind=row['kind'],pairs=len(selected),passed=True,errors=errors,contacts=sum(counts),maximum_contacts=max(counts),
                output_file=file.name,output_sha256=digest(file),direct_device_geometry=True))
            if row['case']%42==0:write_json(path,report)
        report.update(state='checked',passed=True,native_geometry_verified=True,pair_cases=sum(row['pairs'] for row in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('CAD_GEOMETRY_AUDIT',len(report['cases']),report.get('pair_cases'),flush=True);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','native','audit']);args=p.parse_args();{'prepare':prepare,'native':native,'audit':audit}[args.mode]()
