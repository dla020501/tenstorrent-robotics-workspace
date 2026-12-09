"""Same full implicit-fast equations, solved in FP64 on the device.

This component replaces neither the forces nor the Newton contact solve. The
original fixed-gain/affine-bias joint actuators and damping are retained.
"""
import argparse
import ctypes
from pathlib import Path
import re
import subprocess
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

REVISION='1dc5bcb04a51dd1140a2b742353b3446698997f2'
HEADER=ROOT/'tt_isaac/kernels/mujoco_precision_implicit.hpp'
FIELDS=('qM','actuator_moment','qfrc_smooth','qfrc_constraint')


def directory():return DATA/'decplm/mujoco-adaptive/precision-implicit-v1'


def extract(text,name):
    m=re.search(r'^(?:void|int|mjtNum) '+name+r'\(',text,re.M)
    if not m:raise ValueError('Original C function missing: '+name)
    start=text.index('{',m.start());end=start+1;depth=1
    while depth:
        depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[m.start():end]


def generate(folder):
    raw={}
    for name in ('engine_util_blas.c','engine_util_solve.c'):
        raw[name]=subprocess.check_output(['git','-C',str(ROOT/'mujoco'),'show',REVISION+':src/engine/'+name]).decode()
        (folder/name).write_text(raw[name])
    code=raw['engine_util_solve.c'].split('#include',1)[0]+'''#pragma once
#include <math.h>
namespace mujoco_precision_implicit {
using mjtNum=double;
inline double mju_sqrt(double x){return sqrt(x);}
inline void mju_copy(double* a,const double* b,int n){for(int i=0;i<n;i++)a[i]=b[i];}
'''
    code+='inline '+extract(raw['engine_util_blas.c'],'mju_dot')+'\n'
    for name in ('mju_cholFactor','mju_cholSolve'):
        code+='inline '+extract(raw['engine_util_solve.c'],name)+'\n'
    code+='''
// Real metadata: original affine actuator bias velocity coefficients (36),
// followed by original generalized damping (54). Fixed gain has zero derivative.
// The input row stride permits aligned device pages without changing the model.
inline int solve(const float* mass,const float* moment,const float* smooth,
                 const float* constraint,const double* metadata,int stride,
                 double* matrix,double* acceleration) {
  for(int i=0;i<54;i++) {
    acceleration[i]=double(smooth[i])+double(constraint[i]);
    for(int j=0;j<54;j++) {
      double derivative=0;
      for(int k=0;k<36;k++) {
        if(moment[k*stride+i]!=0.f && moment[k*stride+j]!=0.f && metadata[k]!=0.)
          derivative+=double(moment[k*stride+i])*double(moment[k*stride+j])*metadata[k];
      }
      if(i==j)derivative-=metadata[36+i];
      matrix[i*54+j]=double(mass[i*stride+j])-0.005*derivative;
    }
  }
  int rank=mju_cholFactor(matrix,54,1e-15);
  if(rank==54)mju_cholSolve(acceleration,matrix,acceleration,54);
  else for(int i=0;i<54;i++)acceleration[i]=NAN;
  return rank;
}
}
'''
    if HEADER.exists():raise FileExistsError('Preserve implicit precision port')
    HEADER.write_text(code)
    (folder/'portable.cpp').write_text('#include "mujoco_precision_implicit.hpp"\n'
        'extern "C" int solve(const float* m,const float* v,const float* s,const float* c,const double* p,int stride,double* a,double* x)'
        '{return mujoco_precision_implicit::solve(m,v,s,c,p,stride,a,x);}\n')
    subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC','-I'+str(HEADER.parent),
        str(folder/'portable.cpp'),'-o',str(folder/'portable.so')],check=True)


def sources():
    paths=[Path(__file__),HEADER,DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2',
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/mjx/_src/derivative.py',
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/mjx/_src/forward.py']
    paths.extend(directory()/name for name in ('engine_util_blas.c','engine_util_solve.c','portable.cpp','portable.so'))
    return {str(p):digest(p) for p in paths}


def metadata_for(model):
    if ((model.nq,model.nv,model.nu,model.na,model.ntendon)!=(57,54,36,0,0)
        or model.opt.timestep!=.005 or int(model.opt.integrator)!=3 or model.opt.disableflags
        or model.opt.density or model.opt.viscosity or np.any(model.actuator_gaintype!=0)
        or np.any(~np.isin(model.actuator_biastype,[0,1])) or np.any(model.actuator_dyntype!=0)):
        raise ValueError('Original full implicit-fast fixed-gain/affine-bias model required')
    metadata=np.zeros(128,dtype='float64')
    metadata[:36]=model.actuator_biasprm[:,2]*(model.actuator_biastype==1)
    metadata[36:90]=model.dof_damping
    return metadata


def effective(values,metadata):
    mass,moment=(values[k].astype('float64') for k in FIELDS[:2])
    derivative=moment.T@(moment*metadata[:36,None])-np.diag(metadata[36:90])
    return mass-.005*derivative,values['qfrc_smooth'].astype('float64')+values['qfrc_constraint'].astype('float64')


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve implicit precision reference')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    metadata=metadata_for(model);generate(folder);np.savez(folder/'metadata.npz',real=metadata)
    port=ctypes.CDLL(str(folder/'portable.so')).solve
    f64=ctypes.POINTER(ctypes.c_double);f32=ctypes.POINTER(ctypes.c_float)
    port.argtypes=[f32]*4+[f64,ctypes.c_int,f64,f64];port.restype=ctypes.c_int
    names=read_json(DATA/'decplm/runtime/schema.json')['names'];inputs={};cases=[]
    files=[DATA/'decplm/mujoco-adaptive/precision-integrator-v1'/f'case-{i}.npz' for i in range(88)]
    files += [DATA/'decplm/mujoco-adaptive/cad-private-reset-v1'/f'step-{i}.npz' for i in range(4)]
    for index,path in enumerate(files):
        inputs[str(path)]=digest(path)
        with np.load(path) as a:
            values={k:a[str(names[k]) if index<88 else k].astype('float32') for k in FIELDS}
        matrix,rhs=effective(values,metadata);reference=np.linalg.solve(matrix,rhs)
        workspace=np.empty((54,54));result=np.empty(54)
        rank=port(*[values[k].ctypes.data_as(f32) for k in FIELDS],metadata.ctypes.data_as(f64),54,
            workspace.ctypes.data_as(f64),result.ctypes.data_as(f64))
        if rank!=54:raise ValueError('Original effective mass matrix must have full rank')
        np.testing.assert_allclose(result,reference,rtol=1e-10,atol=1e-9)
        residual=float(abs(matrix@result-rhs).max())
        if residual>1e-9:raise AssertionError('FP64 original-equation residual exceeds bound')
        name=f'case-{index}.npz';np.savez(folder/name,**values,expected=reference)
        cases.append(dict(case=index,file=name,passed=True,maximum_error=float(abs(result-reference).max()),residual=residual))
    c=dict(passed=True,cases=cases,sources_sha256=sources(),inputs_sha256=inputs,
        files_sha256={p.name:digest(p) for p in folder.glob('*.npz')},input_names=list(FIELDS),
        complete_velocity_dofs=54,actuators=36,timestep=.005,native_verified=False,
        connected_physics_verified=False,task_success=False,checked_at=now(),
        scope='92 original full-model inputs; same implicit-fast effective mass and force, FP64 Cholesky; no trajectory or speedup credit')
    write_json(folder/'contract.json',c);print('PRECISION_IMPLICIT_CPU',len(cases),flush=True);return c


def checked():
    c=read_json(directory()/'contract.json',{})
    if (not c.get('passed') or len(c.get('cases',[]))!=92 or c.get('sources_sha256')!=sources()
        or not closed(c.get('inputs_sha256'))
        or not closed({str(directory()/k):v for k,v in c.get('files_sha256',{}).items()})):
        raise ValueError('Complete current implicit precision reference required')
    return c


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare',));p.parse_args();prepare()
