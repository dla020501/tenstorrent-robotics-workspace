"""All non-plane groups required by the independently replayed CAD continuations."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_nativeccd_noc_reference import sources as base_sources


def directory():return DATA/'decplm/mujoco-adaptive/cad-additional-v1'


def sources():
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_cad_contacts_build.py',ROOT/'tt_isaac/kernels/mujoco_cad_contacts_api.cpp',ROOT/'tt_isaac/kernels/mujoco_cad_cached_host.cpp',
        ROOT/'outputs/tt_isaac/nativeccd-port-v1/cad-sphere-transform.json',
        DATA/'decplm/mujoco-adaptive/cad-coverage-v1/reference.json',DATA/'decplm/mujoco-adaptive/cad-coverage-v1/audit.json',DATA/'decplm/mujoco-adaptive/cad-coverage-v1/continuations.npz']
    return {**base_sources(),**{str(p):digest(p) for p in paths}}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original independent C required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve additional CAD contact proof')
    for source,name in [('mujoco_cad_contacts_api.cpp','direct.so'),('mujoco_cad_cached_host.cpp','cached.so')]:
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',str(ROOT/'tt_isaac/kernels'/source),'-o',str(folder/name)],check=True)
    code='''#include <mujoco/mujoco.h>
int cad_oracle(const mjModel* m,const mjData* d,int first,int second,double* out){
 mjContact c[50];int n=mjCOLLISIONFUNC[m->geom_type[first]][m->geom_type[second]](m,d,c,first,second,0);
 for(int k=0;k<n;k++){
  double* f=c[k].frame;mju_normalize3(f);
  if(mju_dot3(f+3,f+3)<.25){mju_zero3(f+3);if(f[1]<.5 && f[1]>-.5)f[4]=1;else f[5]=1;}
  double v[3];mju_scl3(v,f,mju_dot3(f,f+3));mju_subFrom3(f+3,v);mju_normalize3(f+3);mju_cross(f+6,f,f+3);
  out[k*13]=c[k].dist;for(int i=0;i<3;i++)out[k*13+1+i]=c[k].pos[i];for(int i=0;i<9;i++)out[k*13+4+i]=f[i];
 }return n;
}'''
    (folder/'oracle.c').write_text(code);base=ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco'
    subprocess.run(['gcc','-std=c11','-O2','-ffp-contract=off','-fPIC','-shared','-I'+str(base/'include'),str(folder/'oracle.c'),str(base/'libmujoco.so.3.3.2'),'-Wl,-rpath,'+str(base),'-o',str(folder/'oracle.so')],check=True)
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float);unsigned=ctypes.POINTER(ctypes.c_uint)
    lib=ctypes.CDLL(str(folder/'direct.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint;direct=lib.cad_contacts
    direct.argtypes=[scalar,integer,single,integer,scalar,scalar,ctypes.c_void_p];direct.restype=ctypes.c_int
    cachelib=ctypes.CDLL(str(folder/'cached.so'));cached=cachelib.cad_cached_contacts
    cached.argtypes=[scalar,integer,single,ctypes.c_uint,unsigned,integer,scalar,scalar,ctypes.c_void_p,ctypes.c_void_p];cached.restype=ctypes.c_int
    cachelib.nativeccd_cache_clear.argtypes=[ctypes.c_void_p];cache=ctypes.create_string_buffer(4096);cachelib.nativeccd_cache_clear(cache)
    work=[ctypes.create_string_buffer(lib.nativeccd_workspace_bytes()) for _ in range(2)]
    oracle=ctypes.CDLL(str(folder/'oracle.so')).cad_oracle;oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int
    root=DATA/'decplm';model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));data=mujoco.MjData(model);original_sizes=model.geom_size.copy()
    if model.opt.enableflags or model.opt.disableflags or model.opt.ccd_iterations!=50 or model.opt.ccd_tolerance!=1e-6:raise ValueError('Original native CCD settings required')
    coverage=read_json(root/'mujoco-adaptive/cad-coverage-v1/reference.json');schema=read_json(root/'runtime/schema.json');wanted=set(coverage['missing_solver_groups'])
    with np.load(root/'runtime/initial.npz') as a:all_geom=a[str(schema['names']['contact.geom'])].copy()
    vertices=np.zeros((len(model.mesh_vert),8),dtype='float32');vertices[:,:3]=model.mesh_vert
    tables=[];packets=[];metadata=[]
    for group in schema['groups']:
        if group['id'] not in wanted or group['types'][0]==0:continue
        for first,second in all_geom[group['contact_start']:group['contact_stop']:group['slots_per_pair']]:
            first,second=int(first),int(second);raw=[];graphs=[];starts=[]
            for geom in (first,second):
                if model.geom_type[geom]==2:raw.append(np.empty((0,3),dtype='float32'));graphs.append(np.empty(0,dtype='int32'));starts.append(0);continue
                if model.geom_type[geom]!=7:raise ValueError('Original extra CAD groups must be sphere/mesh')
                mesh=int(model.geom_dataid[geom]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh]);starts.append(start);raw.append(model.mesh_vert[start:start+count].copy())
                begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph);graphs.append(model.mesh_graph[begin:end].copy().astype('int32'))
            desc=np.array([model.geom_type[first],model.geom_type[second],len(raw[0]),len(raw[1]),len(graphs[0]),len(graphs[1]),50,0],dtype='int32')
            raw=np.concatenate(raw).astype('float32').ravel();graph=np.concatenate(graphs).astype('int32');starts=np.array(starts,dtype='uint32')
            if 16+len(graph)>8176:raise ValueError('Complete original graph exceeds metadata page')
            packet=np.zeros(8192,dtype='uint32');packet[:2]=[first,second];packet[2:10]=desc.view('uint32');packet[10:12]=starts;packet[16:16+len(graph)]=graph.view('uint32')
            packet[8176:]=np.r_[model.geom_size[[first,second]].astype('float32').astype('float64').ravel(),0.,model.opt.ccd_tolerance].view('uint32')
            tables.append((first,second,group['id'],desc,raw,graph,starts));packets.append(packet);metadata.append(dict(group=group['id'],pair=[first,second],slots=group['slots_per_pair']))
    if len(tables)!=379 or len({t[2] for t in tables})!=12:raise ValueError('All12required additional non-plane groups/379pairs required')
    recorded={};inputs=[];indices=[];expected=[];actual=[];counts=[];statistics=[];rows=[]
    report=dict(state='running',passed=False,pid=__import__('os').getpid(),cases=rows,tables=metadata,groups=sorted({t[2] for t in tables}),
        sources_sha256=sources(),recorded_sources_sha256=recorded,all_raw_vertices_preserved=True,all_model_raw_vertices=len(vertices),cache_bytes=4096,
        maximum_error=0.,warning_cases=0,transport_reads=0,transport_hits=0,native_verified=False,connected_physics_verified=False,task_success=False,
        scope='Original public C dispatch versus direct/cached original mesh CCD and verbatim sphere/sphere; CPU-only extra CAD groups')
    def add(position,rotation,pair_id,kind,fp32=True):
        first,second,group,desc,raw,graph,starts=tables[pair_id];model.geom_size[:]=original_sizes.astype('float32').astype('float64') if fp32 else original_sizes
        data.geom_xpos[:]=position;data.geom_xmat[:]=rotation.reshape(-1,9)
        x=np.r_[position[first],rotation[first].ravel(),model.geom_size[first],position[second],rotation[second].ravel(),model.geom_size[second],0.,model.opt.ccd_tolerance].astype('float64')
        ref=np.full((50,13),np.nan);n=oracle(model._address,data._address,first,second,ref.ctypes.data_as(scalar))
        out=np.full((2,13),np.nan);stats=np.zeros((2,10));found=[]
        found.append(direct(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),raw.ctypes.data_as(single),graph.ctypes.data_as(integer),out[0].ctypes.data_as(scalar),stats[0].ctypes.data_as(scalar),work[0]))
        found.append(cached(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),vertices.ctypes.data_as(single),len(vertices),starts.ctypes.data_as(unsigned),graph.ctypes.data_as(integer),out[1].ctypes.data_as(scalar),stats[1].ctypes.data_as(scalar),work[1],cache))
        error=float(abs(out-ref[0]).max()) if n==1 and found==[1,1] else 0. if n==0 and found==[0,0] else None
        passed=bool(n in (0,1) and found==[n,n] and not stats[1,7] and not np.any(stats[:,3]) and (not n or np.allclose(out,ref[0],rtol=5e-10,atol=5e-10)))
        row=dict(case=len(inputs),pair_index=pair_id,group=group,kind=kind,fp32_parameters=fp32,expected_contacts=n,contacts=found,maximum_error=error,warnings=stats[:,3].astype(int).tolist(),passed=passed)
        rows.append(row);inputs.append(x);indices.append(pair_id);expected.append(ref[0]);actual.append(out);counts.append(found);statistics.append(stats)
        report['maximum_error']=max(report['maximum_error'],error or 0.);report['warning_cases']+=int(np.any(stats[:,3]));report['transport_reads']+=int(stats[1,8]);report['transport_hits']+=int(stats[1,9])
        if not passed:raise AssertionError('Additional CAD port differs from original C: '+str(row))
    try:
        for step in (464,532,548,776,864,1080,1600,2000):
            file=root/'rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz';recorded[str(file)]=digest(file)
            with np.load(file) as a:position=a['after_geom_xpos'].copy();rotation=a['after_geom_xmat'].copy()
            for fp32 in (False,True):
                for i in range(len(tables)):add(position,rotation,i,f'actual-native-{step}',fp32)
            print('ADDITIONAL_CAD_ACTUAL',step,len(inputs),flush=True)
        file=root/'mujoco-adaptive/cad-coverage-v1/continuations.npz';recorded[str(file)]=digest(file)
        with np.load(file) as a:
            for seed in range(4):
                for step in (0,8,16,24,32,48,63):
                    position=a['geom_xpos'][seed,step].copy();rotation=a['geom_xmat'][seed,step].copy()
                    for i in range(len(tables)):add(position,rotation,i,f'cpu-continuation-{seed}-{step}')
        for i,(first,second,group,*_) in enumerate(tables):
            if group!='g81':continue
            radius=float(np.float32(original_sizes[first,0]))+float(np.float32(original_sizes[second,0]))
            for angle in (0.,np.pi/2,np.pi):
                c,s=np.cos(angle),np.sin(angle)
                for scale in (0.,.5,.999999,1.,1.000001,1.01,1.5,2.):
                    position=np.zeros((model.ngeom,3));rotation=np.broadcast_to(np.eye(3),(model.ngeom,3,3)).copy();rotation[second]=np.array([[1,0,0],[0,c,-s],[0,s,c]]);position[second,0]=radius*scale
                    add(position,rotation,i,f'original-sphere-degenerate-{angle}-{scale}')
        rng=np.random.default_rng(379081)
        for case in range(1024):
            i=case%len(tables);first,second,*_=tables[i];position=np.zeros((model.ngeom,3));rotation=np.broadcast_to(np.eye(3),(model.ngeom,3,3)).copy()
            for geom in (first,second):
                quat=rng.normal(size=4);quat/=np.linalg.norm(quat);mujoco.mju_quat2Mat(rotation[geom].reshape(-1),quat)
            position[first]=rng.normal(size=3)*.1;delta=rng.normal(size=3);delta/=np.linalg.norm(delta);position[second]=position[first]+delta*float(model.geom_rbound[first]+model.geom_rbound[second])*rng.uniform(0,1.3)
            if case%2:position=position.astype('float32');rotation=rotation.astype('float32')
            add(position,rotation,i,f'seeded-random-{case}')
        if len(inputs)!=18780:raise ValueError('Incomplete additional CAD coverage')
        np.savez(folder/'all-cases.npz',inputs=np.array(inputs),pair_indices=np.array(indices,dtype='int32'),expected=np.array(expected),actual=np.array(actual),counts=np.array(counts),stats=np.array(statistics))
        np.savez(folder/'geometry.npz',packed=np.array(packets),vertices=vertices,pairs=np.array([(t[0],t[1]) for t in tables],dtype='int32'))
        report.update(state='checked',passed=True,outputs_sha256={name:digest(folder/name) for name in ('all-cases.npz','geometry.npz','direct.so','cached.so','oracle.so','oracle.c')},
            oracle_sources_sha256={str(base/'libmujoco.so.3.3.2'):digest(base/'libmujoco.so.3.3.2')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    print('ADDITIONAL_CAD_CPU_PASS',len(inputs),report['maximum_error'],flush=True);return report


if __name__=='__main__':prepare()
