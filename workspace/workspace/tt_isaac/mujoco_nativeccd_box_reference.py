"""Independent original-C versus portable GJK/EPA/support/workspace proof."""
import ctypes
import os
from pathlib import Path
import subprocess

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-box-v1'


def sources():
    names=['mujoco_nativeccd_types.hpp','mujoco_nativeccd_definitions.hpp','mujoco_nativeccd_device_port.hpp','mujoco_nativeccd_box_api.cpp','mujoco_cbox_support.hpp']
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_build.py',ROOT/'tt_isaac/mujoco_nativeccd_box_build.py',ROOT/'tt_isaac/mujoco_nativeccd_device_build.py',ROOT/'tt_isaac/kernels/mujoco_nativeccd_device_api.cpp',*[ROOT/'tt_isaac/kernels'/n for n in names],
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',DATA/'decplm/runtime/initial.npz']
    return {str(p):digest(p) for p in paths}


def build_library(folder):
    subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',
        str(ROOT/'tt_isaac/kernels/mujoco_nativeccd_box_api.cpp'),'-o',str(folder/'portable.so')],check=True)
    # Original public convex entry, original support callbacks and original
    # GJK/EPA implementation. Only the original driver frame completion is local.
    code='''#include <mujoco/mujoco.h>
extern int mjc_Convex(const mjModel*,const mjData*,mjContact*,int,int,mjtNum);
int oracle(const mjModel* m,const mjData* d,int first,int second,double* output){
 mjContact contact[50];int n=mjc_Convex(m,d,contact,first,second,0);
 for(int k=0;k<n;k++){
  double* f=contact[k].frame;mju_normalize3(f);
  if(mju_dot3(f+3,f+3)<.25){mju_zero3(f+3);if(f[1]<.5 && f[1]>-.5)f[4]=1;else f[5]=1;}
  double scale=mju_dot3(f,f+3),tmp[3];mju_scl3(tmp,f,scale);mju_subFrom3(f+3,tmp);mju_normalize3(f+3);mju_cross(f+6,f,f+3);
  output[k*13]=contact[k].dist;for(int i=0;i<3;i++)output[k*13+1+i]=contact[k].pos[i];for(int i=0;i<9;i++)output[k*13+4+i]=f[i];
 }return n;
}'''
    (folder/'oracle.c').write_text(code)
    base=ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco'
    subprocess.run(['gcc','-O2','-std=c11','-ffp-contract=off','-fPIC','-shared','-I'+str(base/'include'),str(folder/'oracle.c'),
        str(base/'libmujoco.so.3.3.2'),'-Wl,-rpath,'+str(base),'-o',str(folder/'oracle.so')],check=True)
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float)
    lib=ctypes.CDLL(str(folder/'portable.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint
    function=lib.nativeccd_contacts;function.argtypes=[scalar,integer,single,integer,scalar,scalar,ctypes.c_void_p];function.restype=ctypes.c_int
    oracle=ctypes.CDLL(str(folder/'oracle.so')).oracle;oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int
    return lib,function,oracle


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent original C3.3.2 required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve native CCD reference')
    lib,function,oracle=build_library(folder);workspace=ctypes.create_string_buffer(lib.nativeccd_workspace_bytes());ctypes.memset(workspace,0xa5,len(workspace))
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float)
    root=DATA/'decplm';m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));d=mujoco.MjData(m)
    if m.opt.disableflags or m.opt.enableflags or m.opt.ccd_iterations!=50 or m.opt.ccd_tolerance!=1e-6:
        raise ValueError('Preserve original native CCD mode/iteration/tolerance')
    schema=read_json(root/'runtime/schema.json')
    with np.load(root/'runtime/initial.npz') as a:all_geom=a[str(schema['names']['contact.geom'])].copy()
    tables=[];pair_ids={};packed=[];recorded={}
    for group_id in ('g15','g21'):
        g=next(g for g in schema['groups'] if g['id']==group_id)
        for first,second in all_geom[g['contact_start']:g['contact_stop']:g['slots_per_pair']]:
            first,second=int(first),int(second);vertices=[];graphs=[]
            for geom in (first,second):
                if m.geom_type[geom] in (2,6):vertices.append(np.empty((0,3),dtype='float32'));graphs.append(np.empty(0,dtype='int32'));continue
                mesh=int(m.geom_dataid[geom]);start=int(m.mesh_vertadr[mesh]);count=int(m.mesh_vertnum[mesh])
                vertices.append(m.mesh_vert[start:start+count].copy())
                start=int(m.mesh_graphadr[mesh]);stop=int(m.mesh_graphadr[mesh+1]) if mesh+1<m.nmesh else len(m.mesh_graph)
                if start<0 or stop<=start:raise ValueError('Expected original complete mesh hillclimb graph')
                graphs.append(m.mesh_graph[start:stop].copy())
            desc=np.array([m.geom_type[first],m.geom_type[second],len(vertices[0]),len(vertices[1]),len(graphs[0]),len(graphs[1]),50,0],dtype='int32')
            verts=np.concatenate(vertices).astype('float32').ravel();graph=np.concatenate(graphs).astype('int32')
            blob=np.zeros(8192,dtype='uint32');blob[:2]=[first,second];blob[2:10]=desc.view('uint32')
            stop=16+len(verts)+len(graph)
            if stop>len(blob):raise ValueError('Complete original mesh data exceeds declared input page')
            blob[16:16+len(verts)]=verts.view('uint32');blob[16+len(verts):stop]=graph.view('uint32')
            pair_ids[(first,second)]=len(tables);tables.append((first,second,group_id,desc,verts,graph));packed.append(blob)
    inputs=[];indices=[];expected=[];actuals=[];counts=[];stats=[];cases=[];original_sizes=m.geom_size.copy()
    report=dict(state='running',passed=False,cases=[],workspace_bytes=len(workspace),tables=len(tables),sources_sha256=sources(),
        recorded_sources_sha256=recorded,native_verified=False,task_success=False,maximum_error=0.,warning_cases=0,
        scope='Complete original box/mesh support callbacks/GJK/EPA/explicit workspace versus original C convex; CPU-only')
    def add(position,rotation,pair_id,kind,fp32_parameters):
        first,second,group,desc,verts,graph=tables[pair_id]
        m.geom_size[:]=original_sizes.astype('float32').astype('float64') if fp32_parameters else original_sizes
        d.geom_xpos[:]=position;d.geom_xmat[:]=rotation.reshape(-1,9)
        x=np.r_[position[first],rotation[first].ravel(),m.geom_size[first],position[second],rotation[second].ravel(),m.geom_size[second],0.,m.opt.ccd_tolerance].astype('float64')
        ref=np.full((50,13),np.nan);n=oracle(m._address,d._address,first,second,ref.ctypes.data_as(scalar))
        out=np.full(13,np.nan);details=np.zeros(8)
        count=function(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),verts.ctypes.data_as(single),graph.ctypes.data_as(integer),out.ctypes.data_as(scalar),details.ctypes.data_as(scalar),workspace)
        error=float(abs(out-ref[0]).max()) if n==1==count else 0. if n==0==count else None
        passed=n==count and n<=1 and (not n or bool(np.allclose(out,ref[0],rtol=5e-10,atol=5e-10)))
        row=dict(case=len(cases),pair_index=pair_id,group=group,kind=kind,fp32_parameters=fp32_parameters,
            contacts=count,expected_contacts=n,maximum_error=error,warnings=int(details[3]),passed=passed)
        inputs.append(x);indices.append(pair_id);expected.append(ref[0]);actuals.append(out);counts.append(count);stats.append(details);cases.append(row)
        report['maximum_error']=max(report['maximum_error'],error or 0.);report['warning_cases']+=int(details[3]!=0)
        if not passed:raise AssertionError('Portable CCD differs from independent C: '+str(row))
    try:
        for step in (768,772,775,776,777,784,800,840):
            path=root/'rollouts/mujoco-policy-g29-215592abadef428e/physics'/f'step-{step:05d}.npz';recorded[str(path)]=digest(path)
            with np.load(path) as a:position=a['after_geom_xpos'].copy();rotation=a['after_geom_xmat'].copy()
            for fp32 in (False,True):
                for i in range(len(tables)):add(position,rotation,i,f'actual-native-geometry-{step}',fp32)
            print('NATIVECCD_CPU_ACTUAL',step,len(cases),report['maximum_error'],flush=True)
        for group in ('g15','g21'):
            selected=[i for i,t in enumerate(tables) if t[2]==group]
            for case in range(3):
                path=root/f'contacts/{group}/input-{case}.npz';recorded[str(path)]=digest(path)
                with np.load(path) as a:position=a['position'].copy();rotation=a['rotation'].copy()
                for i in selected:add(position,rotation,i,f'{group}-boundary-{case}',True)
        rng=np.random.default_rng(490312)
        for case in range(512):
            i=case%len(tables);first,second,*_=tables[i]
            position=np.zeros((m.ngeom,3));rotation=np.broadcast_to(np.eye(3),(m.ngeom,3,3)).copy()
            for geom in (first,second):
                quat=rng.normal(size=4);quat/=np.linalg.norm(quat);mujoco.mju_quat2Mat(rotation[geom].reshape(-1),quat)
            position[first]=rng.normal(size=3)*.1
            delta=rng.normal(size=3);delta/=np.linalg.norm(delta);delta*=float(m.geom_rbound[first]+m.geom_rbound[second])*rng.uniform(0,1.3)
            position[second]=position[first]+delta
            # Actual runtime geometry is FP32. Test the F64 input path as well.
            if case%2:position=position.astype('float32');rotation=rotation.astype('float32')
            add(position,rotation,i,f'seeded-random-{case}',True)
        np.savez(folder/'all-cases.npz',inputs=np.array(inputs),pair_indices=np.array(indices,dtype='int32'),expected=np.array(expected),
            actual=np.array(actuals),counts=np.array(counts),stats=np.array(stats))
        np.savez(folder/'geometry.npz',packed=np.array(packed),pairs=np.array([(t[0],t[1]) for t in tables],dtype='int32'))
        report.update(state='checked',passed=True,cases=cases,recorded_sources_sha256=recorded,
            output_sha256=digest(folder/'all-cases.npz'),geometry_sha256=digest(folder/'geometry.npz'),
            library_sha256=digest(folder/'portable.so'),oracle_sha256=digest(folder/'oracle.so'),
            oracle_sources_sha256={str(folder/'oracle.c'):digest(folder/'oracle.c'),
                str(ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2'):digest(ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',cases=cases);raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    print('NATIVECCD_CPU_REFERENCE',len(cases),report['maximum_error'],report['warning_cases'],flush=True);return report


if __name__=='__main__':prepare()
