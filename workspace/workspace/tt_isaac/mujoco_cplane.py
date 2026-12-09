"""Exact pinned C plane-box manifold, independent CPU and device proofs."""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/cplane-v1'


def sources():
    return {str(p):digest(p) for p in [Path(__file__),ROOT/'tt_isaac/mujoco_cplane_device.py',
        ROOT/'tt_isaac/kernels/mujoco_cplane_api.cpp',ROOT/'tt_isaac/kernels/mujoco_cplane_geometry_reader.cpp',
        ROOT/'tt_isaac/kernels/mujoco_cbox_support.hpp',DATA/'decplm/runtime/schema.json',DATA/'decplm/runtime/initial.npz',DATA/'decplm/scene-mjx.mjb']}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned C3.3.2 required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve C plane reference')
    library=folder/'plane.so';subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',
        str(ROOT/'tt_isaac/kernels/mujoco_cplane_api.cpp'),'-o',str(library)],check=True)
    f=ctypes.CDLL(str(library)).cplane_contacts_workspace
    f.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),ctypes.c_void_p];f.restype=ctypes.c_int
    original=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));schema=read_json(DATA/'decplm/runtime/schema.json')
    g=schema['groups'][0]
    with np.load(DATA/'decplm/runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])][g['contact_start']:g['contact_stop']:4]
    if len(pairs)!=15 or g['types']!=[0,6]:raise ValueError('Preserve all15 plane-box pairs')
    metadata=np.zeros((15,16),dtype='uint32');metadata[:,:2]=pairs
    metadata[:,2:]=np.c_[original.geom_size[pairs[:,0]],original.geom_size[pairs[:,1]],np.zeros(15)].astype('float64').view('uint32').reshape(15,14)
    records={};inputs=[];kinds=[]
    for step in (1,32,400,450,460,461,462,463,476,526,550,600,800,1000,1200):
        path=DATA/'decplm/rollouts/mujoco-policy-ground-01/physics'/f'step-{step:05d}.npz';records[str(path)]=digest(path)
        with np.load(path) as a:inputs.append((a['after_geom_xpos'].copy(),a['after_geom_xmat'].copy()))
        kinds.append(dict(kind='actual-original-native-geometry',step=step))
    path=DATA/'decplm/mujoco-adaptive/cbox-connected-v1/actual-2.npz';records[str(path)]=digest(path)
    with np.load(path) as a:inputs.append((a['geom_xpos'].copy(),a['geom_xmat'].copy()))
    kinds.append(dict(kind='actual-corrected-world-geometry',step=476))
    for angle in (0.,.03,.2,np.pi/4):
        for height in (-.01,0.,.1,1.,1.001):
            p=np.zeros((118,3),dtype='float32');r=np.broadcast_to(np.eye(3,dtype='float32'),(118,3,3)).copy()
            c,s=np.cos(angle),np.sin(angle);r[1]=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype='float32')
            p[1,2]=height*original.geom_size[1,2]
            inputs.append((p,r));kinds.append(dict(kind='tilted-ground-witness',angle=angle,height=height))
    xml='<mujoco><worldbody><geom name="plane" type="plane" size="1 1 .1"/><body><freejoint/><geom name="box" type="box" size="1 1 1"/></body></worldbody><contact><pair geom1="plane" geom2="box" condim="3"/></contact></mujoco>'
    model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    cases=[]
    for case,((position,rotation),kind) in enumerate(zip(inputs,kinds)):
        expected=np.full((15,4,13),np.nan);counts=[]
        for i,(first,second) in enumerate(pairs):
            model.geom_size[1]=original.geom_size[second];model.geom_rbound[1]=np.linalg.norm(model.geom_size[1])
            data.geom_xpos[:]=position[[first,second]];data.geom_xmat[:]=rotation[[first,second]].reshape(2,9)
            mujoco.mj_collision(model,data);n=data.ncon;counts.append(n)
            ref=np.c_[data.contact.dist,data.contact.pos,data.contact.frame];expected[i,:n]=ref
            x=np.r_[position[first],rotation[first].ravel(),original.geom_size[first],position[second],rotation[second].ravel(),original.geom_size[second],0.].astype('float64')
            out=np.full((4,13),np.nan);count=f(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),None)
            if count!=n:raise ValueError('CPU C plane port count differs')
            np.testing.assert_array_equal(out[:n],ref)
        file=folder/f'case-{case}.npz';np.savez(file,position=position,rotation=rotation,metadata=metadata,expected=expected,counts=np.array(counts))
        cases.append(dict(case=case,**kind,file=file.name,sha256=digest(file),passed=True,max_contacts=max(counts)))
    report=dict(state='checked',passed=True,sources_sha256=sources(),recorded_sources_sha256=records,cases=cases,
        library_sha256=digest(library),pairs=15,cpu_pair_cases=len(cases)*15,maximum_cpu_error=0,
        scope='Complete original C bottom-corner selection; no MJX1mm support-skin reduction; CPU proof only until native validation',task_success=False,checked_at=now())
    write_json(folder/'reference.json',report);print('CPLANE_REFERENCE',len(cases),len(cases)*15,flush=True);return report


def checked():
    folder=directory();r=read_json(folder/'reference.json',{})
    if not r.get('passed') or r.get('sources_sha256')!=sources() or len(r.get('cases',[]))!=36:
        raise ValueError('Require complete current C plane-box CPU proof')
    for path,sha in r['recorded_sources_sha256'].items():
        if not Path(path).is_file() or digest(path)!=sha:raise ValueError('Actual plane geometry changed')
    for case in r['cases']:
        if digest(folder/case['file'])!=case['sha256']:raise ValueError('C plane reference output changed')
    if digest(folder/'plane.so')!=r['library_sha256']:raise ValueError('C plane scalar library changed')
    return r


def native():
    r=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve C plane native proof')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),
        reference_sha256=digest(folder/'reference.json'),physics_cpu_fallback=False,task_success=False)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            torch.set_num_threads(1)
            from .generated_runtime import device_only
            from .mujoco_cplane_device import DevicePlaneContacts
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(folder/'case-0.npz') as a:detector=DevicePlaneContacts(device,utils,a['metadata'])
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for case in r['cases']:
                with np.load(folder/case['file']) as a:inputs={k:a[k].copy() for k in a.files}
                position,rotation=upload(inputs['position']),upload(inputs['rotation'])
                with device_only(utils):outputs=detector(position,rotation)
                actual={n:ttnn.to_torch(t).numpy().copy() for n,t in zip(('dist','pos','frame'),outputs)}
                actual['counts']=ttnn.to_torch(detector.outputs[3]).numpy().copy()
                file=folder/f"actual-{case['case']}.npz";np.savez(file,**actual)
                ref=inputs['expected'];dist=np.ones((15,4),dtype='float32');pos=np.zeros((15,4,3),dtype='float32')
                frame=np.broadcast_to(np.eye(3,dtype='float32'),(15,4,3,3)).copy()
                for i,n in enumerate(inputs['counts']):
                    dist[i,:n]=ref[i,:n,0];pos[i,:n]=ref[i,:n,1:4];frame[i,:n]=ref[i,:n,4:].reshape(n,3,3)
                np.testing.assert_array_equal(actual['counts'][:,0],inputs['counts'])
                for name,expected in (('dist',dist.ravel()),('pos',pos.reshape(-1,3)),('frame',frame.reshape(-1,3,3))):
                    np.testing.assert_array_equal(actual[name],expected)
                row=dict(case=case['case'],passed=True,maximum_error=0,output_file=file.name,output_sha256=digest(file))
                report['cases'].append(row);report['state']='running';write_json(path,report)
                print('CPLANE_NATIVE',case['case'],flush=True)
            report.update(state='checked',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


def checked_native():
    checked();folder=directory();r=read_json(folder/'native.json',{})
    if not r.get('passed') or r.get('sources_sha256')!=sources() or r.get('reference_sha256')!=digest(folder/'reference.json') \
            or len(r.get('cases',[]))!=36 or {v.get('case') for v in r['cases']}!=set(range(36)):
        raise ValueError('Require actual complete C plane-box native proof')
    for case in r['cases']:
        if not case.get('passed') or digest(folder/case['output_file'])!=case.get('output_sha256'):
            raise ValueError('C plane native output changed')
    return folder,r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','native']);args=p.parse_args();{'prepare':prepare,'native':native}[args.mode]()
