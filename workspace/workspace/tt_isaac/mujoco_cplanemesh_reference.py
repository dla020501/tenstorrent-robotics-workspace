"""Original C plane/mesh support order and all3contacts, full raw vertex cache."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_nativeccd_build import REVISION


def directory():return DATA/'decplm/mujoco-adaptive/cplanemesh-v1'


def sources():
    from .mujoco_nativeccd_noc_reference import sources as previous
    paths=[Path(__file__),ROOT/'tt_isaac/kernels/mujoco_cplanemesh_api.cpp',ROOT/'tt_isaac/kernels/mujoco_cplanemesh_cached_host.cpp',
        DATA/'decplm/mujoco-adaptive/cad-coverage-v1/reference.json',DATA/'decplm/mujoco-adaptive/cad-coverage-v1/continuations.npz']
    return {**previous(),**{str(p):digest(p) for p in paths}}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original independent C3.3.2 required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve plane/mesh proof')
    raw=subprocess.check_output(['git','-C',str(ROOT/'mujoco'),'show',REVISION+':src/engine/engine_collision_convex.c'])
    (folder/'upstream-engine-collision-convex.c').write_bytes(raw)
    for name,target in [('mujoco_cplanemesh_api.cpp','direct.so'),('mujoco_cplanemesh_cached_host.cpp','cached.so')]:
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',str(ROOT/'tt_isaac/kernels'/name),'-o',str(folder/target)],check=True)
    code='''#include <mujoco/mujoco.h>
int plane_oracle(const mjModel* m,const mjData* d,int first,int second,double* out){
 mjContact c[50];int n=mjCOLLISIONFUNC[mjGEOM_PLANE][mjGEOM_MESH](m,d,c,first,second,0);
 for(int k=0;k<n;k++){
  double* f=c[k].frame;mju_normalize3(f);
  if(mju_dot3(f+3,f+3)<.25){mju_zero3(f+3);if(f[1]<.5 && f[1]>-.5)f[4]=1;else f[5]=1;}
  double v[3];mju_scl3(v,f,mju_dot3(f,f+3));mju_subFrom3(f+3,v);mju_normalize3(f+3);mju_cross(f+6,f,f+3);
  out[k*13]=c[k].dist;for(int i=0;i<3;i++)out[k*13+1+i]=c[k].pos[i];for(int i=0;i<9;i++)out[k*13+4+i]=f[i];
 }return n;
}'''
    (folder/'oracle.c').write_text(code);base=ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco'
    subprocess.run(['gcc','-std=c11','-O2','-ffp-contract=off','-fPIC','-shared','-I'+str(base/'include'),str(folder/'oracle.c'),
        str(base/'libmujoco.so.3.3.2'),'-Wl,-rpath,'+str(base),'-o',str(folder/'oracle.so')],check=True)
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float)
    lib=ctypes.CDLL(str(folder/'direct.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint;direct=lib.cplanemesh_contacts
    direct.argtypes=[scalar,integer,single,integer,scalar,scalar,ctypes.c_void_p];direct.restype=ctypes.c_int
    cached_lib=ctypes.CDLL(str(folder/'cached.so'));cached=cached_lib.cplanemesh_cached_contacts
    cached.argtypes=[scalar,integer,single,ctypes.c_uint,ctypes.c_uint,integer,scalar,scalar,ctypes.c_void_p,ctypes.c_void_p];cached.restype=ctypes.c_int
    cached_lib.cplanemesh_cache_clear.argtypes=[ctypes.c_void_p];cache=ctypes.create_string_buffer(4096);cached_lib.cplanemesh_cache_clear(cache)
    workspaces=[ctypes.create_string_buffer(lib.nativeccd_workspace_bytes()) for _ in range(2)]
    oracle=ctypes.CDLL(str(folder/'oracle.so')).plane_oracle;oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=mujoco.MjData(model);schema=read_json(DATA/'decplm/runtime/schema.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:all_pairs=a[str(schema['names']['contact.geom'])].copy()
    vertices=np.zeros((len(model.mesh_vert),8),dtype='float32');vertices[:,:3]=model.mesh_vert
    tables=[];packets=[]
    for group in schema['groups']:
        if group['types']!=[0,7]:continue
        for first,second in all_pairs[group['contact_start']:group['contact_stop']:group['slots_per_pair']]:
            first,second=int(first),int(second);mesh=int(model.geom_dataid[second]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
            begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph)
            graph=model.mesh_graph[begin:end].copy().astype('int32');raw_vertices=model.mesh_vert[start:start+count].copy().ravel()
            descriptor=np.array([0,7,0,count,0,len(graph),50,0],dtype='int32')
            packet=np.zeros(8192,dtype='uint32');packet[:2]=[first,second];packet[2:10]=descriptor.view('uint32');packet[11]=start
            if 16+len(graph)>8174:raise ValueError('Full plane/mesh graph overlaps constants')
            packet[16:16+len(graph)]=graph.view('uint32');packet[8174:]=np.r_[model.geom_size[[first,second]].astype('float32').astype('float64').ravel(),0.,model.opt.ccd_tolerance,model.geom_rbound[second]].view('uint32')
            tables.append((first,second,group['id'],descriptor,raw_vertices,graph,start));packets.append(packet)
    if len(tables)!=46:raise ValueError('All46original plane/mesh pairs required')
    recorded={};inputs=[];indices=[];expected=[];actual=[];counts=[];statistics=[];rows=[]
    report=dict(state='running',passed=False,cpu_verified=False,native_verified=False,task_success=False,cases=rows,
        pairs=46,groups=sorted({t[2] for t in tables}),all_model_raw_vertices=len(vertices),cache_bytes=4096,
        original_contact_capacity=3,original_slot_capacity=4,workspace_bytes=len(workspaces[0]),sources_sha256=sources(),recorded_sources_sha256=recorded,
        maximum_error=0.,transport_reads=0,transport_hits=0,warning_cases=0,original_revision=REVISION,
        scope='CPU-only original libccd plane/mesh traversal and all3contacts, all46full-scene pairs; device and full solver support pending')
    def add(position,rotation,pair_id,kind):
        first,second,group,desc,raw,graph,start=tables[pair_id]
        data.geom_xpos[:]=position;data.geom_xmat[:]=rotation.reshape(-1,9)
        x=np.r_[position[first],rotation[first].ravel(),model.geom_size[first],position[second],rotation[second].ravel(),model.geom_size[second],0.,model.opt.ccd_tolerance,model.geom_rbound[second]].astype('float64')
        ref=np.full((50,13),np.nan);n=oracle(model._address,data._address,first,second,ref.ctypes.data_as(scalar))
        out=np.full((2,3,13),np.nan);stats=np.zeros((2,10));found=[]
        found.append(direct(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),raw.ctypes.data_as(single),graph.ctypes.data_as(integer),out[0].ctypes.data_as(scalar),stats[0].ctypes.data_as(scalar),workspaces[0]))
        found.append(cached(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),vertices.ctypes.data_as(single),len(vertices),start,graph.ctypes.data_as(integer),out[1].ctypes.data_as(scalar),stats[1].ctypes.data_as(scalar),workspaces[1],cache))
        error=float(abs(out[:,:n]-ref[:n]).max()) if n and n<=3 and found==[n,n] else 0. if n==0 and found==[0,0] else None
        passed=bool(n in range(4) and found==[n,n] and not stats[1,7] and not np.any(stats[:,3])
            and (not n or np.allclose(out[:,:n],ref[:n],atol=5e-10,rtol=5e-10)))
        row=dict(case=len(inputs),pair_index=pair_id,group=group,kind=kind,expected_contacts=n,contacts=found,maximum_error=error,
            transport_reads=int(stats[1,8]),transport_hits=int(stats[1,9]),passed=passed)
        rows.append(row);inputs.append(x);indices.append(pair_id);expected.append(ref[:3]);actual.append(out);counts.append(found);statistics.append(stats)
        report['maximum_error']=max(report['maximum_error'],error or 0.);report['transport_reads']+=int(stats[1,8]);report['transport_hits']+=int(stats[1,9]);report['warning_cases']+=int(np.any(stats[:,3]))
        if not passed:raise AssertionError('Plane/mesh port differs from original C: '+str(row))
    try:
        for step in (464,532,548,776,864,1080,1600,2000):
            file=DATA/'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz';recorded[str(file)]=digest(file)
            with np.load(file) as a:position=a['after_geom_xpos'].copy();rotation=a['after_geom_xmat'].copy()
            for i in range(len(tables)):add(position,rotation,i,f'actual-native-{step}')
        file=DATA/'decplm/mujoco-adaptive/cad-coverage-v1/continuations.npz';recorded[str(file)]=digest(file)
        with np.load(file) as a:
            for seed in range(4):
                for step in (0,8,16,24,32,48,63):
                    position=a['geom_xpos'][seed,step].copy();rotation=a['geom_xmat'][seed,step].copy()
                    for i in range(len(tables)):add(position,rotation,i,f'cpu-continuation-{seed}-{step}')
        for i,(_,second,*_) in enumerate(tables):
            mesh=int(model.geom_dataid[second]);begin=int(model.mesh_vertadr[mesh]);end=begin+int(model.mesh_vertnum[mesh]);raw=model.mesh_vert[begin:end]
            for angle in (0.,.03,.2,np.pi/4):
                c,s=np.cos(angle),np.sin(angle);r=np.array([[c,0,s],[0,1,0],[-s,0,c]])
                lowest=float((raw.astype('float64')@r[2]).min())
                for offset in (-.01,-1e-5,0.,1e-8,1e-5,.001,.01,.1):
                    position=np.zeros((model.ngeom,3));rotation=np.broadcast_to(np.eye(3),(model.ngeom,3,3)).copy();rotation[second]=r;position[second,2]=-lowest+offset
                    add(position,rotation,i,f'tilted-boundary-{angle}-{offset}')
        rng=np.random.default_rng(460312)
        for case in range(512):
            i=case%len(tables);first,second,*_=tables[i];position=np.zeros((model.ngeom,3));rotation=np.broadcast_to(np.eye(3),(model.ngeom,3,3)).copy()
            for geom in (first,second):
                quat=rng.normal(size=4);quat/=np.linalg.norm(quat);mujoco.mju_quat2Mat(rotation[geom].reshape(-1),quat)
            position[second]=rng.normal(size=3)*model.geom_rbound[second]
            if case%2:position=position.astype('float32');rotation=rotation.astype('float32')
            add(position,rotation,i,f'seeded-random-{case}')
        if len(inputs)!=3640:raise ValueError('Complete plane/mesh fixture coverage required')
        np.savez(folder/'all-cases.npz',inputs=np.array(inputs),pair_indices=np.array(indices,dtype='int32'),expected=np.array(expected),actual=np.array(actual),counts=np.array(counts),stats=np.array(statistics))
        np.savez(folder/'geometry.npz',packed=np.array(packets),vertices=vertices,pairs=np.array([(t[0],t[1]) for t in tables],dtype='int32'))
        files=('all-cases.npz','geometry.npz','direct.so','cached.so','oracle.so','oracle.c','upstream-engine-collision-convex.c')
        report.update(state='checked',passed=True,cpu_verified=True,outputs_sha256={name:digest(folder/name) for name in files},
            oracle_sources_sha256={str(base/'libmujoco.so.3.3.2'):digest(base/'libmujoco.so.3.3.2')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    print('PLANE_MESH_CPU_PASS',len(inputs),report['maximum_error'],flush=True);return report


if __name__=='__main__':prepare()
