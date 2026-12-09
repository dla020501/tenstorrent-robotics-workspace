"""Execute pinned PhysX material/projection code through scalar C++ facades.

This verifies the original equations, not the full SDK ABI, contact preparation,
friction-patch correlation, or complete TGS simulation.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .storage import read_json
from .decplm_parameter_world import digest


def build(directory):
    directory=Path(directory);upstream=directory/'upstream-physx-5.4.2'
    for name,record in read_json(upstream/'sources.json').items():
        if digest(upstream/name)!=record['sha256']:raise ValueError('Pinned PhysX source changed: '+name)
    target=directory/'cpp-oracle';target.mkdir(exist_ok=True)
    stub=r'''#pragma once
#include <algorithm>
#define PX_CUDA_CALLABLE
#define PX_FORCE_INLINE inline
namespace physx {
using PxReal=float; using PxI32=int; using PxU32=unsigned;
template<class T> T PxMax(T a,T b){return std::max(a,b);}
template<class T> T PxMin(T a,T b){return std::min(a,b);}
namespace intrinsics { inline float fsel(float c,float a,float b){return c>=0?a:b;} }
struct PxCombineMode {enum Enum {eAVERAGE=0,eMIN=1,eMULTIPLY=2,eMAX=3};};
struct PxMaterialFlag {enum Enum {eDISABLE_FRICTION=1,eDISABLE_STRONG_FRICTION=2,eCOMPLIANT_ACCELERATION_SPRING=4};};
struct PxsMaterialData {
 float staticFriction,dynamicFriction,restitution,damping=0;unsigned flags=0;int frictionMode,restitutionMode;
 PxCombineMode::Enum getFrictionCombineMode()const{return PxCombineMode::Enum(frictionMode);}
 PxCombineMode::Enum getRestitutionCombineMode()const{return PxCombineMode::Enum(restitutionMode);}
 PxCombineMode::Enum getDampingCombineMode()const{return PxCombineMode::Enum(restitutionMode);}
};
}
'''
    (target/'PxsMaterialCore.h').write_text(stub)
    original=(upstream/'DyTGSContactPrep.cpp').read_text()
    start=original.rindex('const FloatV totalImpulse = FSqrt')
    last='const FloatV deltaF1 = FSub(newAppliedForce1, appliedForce1);'
    end=original.index(last,start)+len(last);projection=original[start:end]
    if 'FIsGrtr(totalImpulse, FMul(maxFrictionImpulse, frictionScale))' not in projection:
        raise ValueError('Review changed original TGS friction-pair projection')
    prefix=r'''#include <cmath>
#include "PxsMaterialCombiner.h"
using FloatV=float;using BoolV=bool;
inline float FAdd(float a,float b){return a+b;}inline float FSub(float a,float b){return a-b;}
inline float FMul(float a,float b){return a*b;}inline float FDiv(float a,float b){return a/b;}
inline float FSqrt(float a){return std::sqrt(a);}inline float FMin(float a,float b){return std::min(a,b);}
inline bool FIsGrtr(float a,float b){return a>b;}inline float FSel(bool c,float a,float b){return c?a:b;}
inline bool BOr(bool a,bool b){return a||b;}
extern "C" void combine_many(int count,const float* a,const float* b,const int* ma,const int* mb,float* out){
 for(int i=0;i<count;++i){
  physx::PxsMaterialData x{a[i*3],a[i*3+1],a[i*3+2]},y{b[i*3],b[i*3+1],b[i*3+2]};
  x.frictionMode=ma[i*2];x.restitutionMode=ma[i*2+1];y.frictionMode=mb[i*2];y.restitutionMode=mb[i*2+1];
  unsigned flags=0;float damping=0;
  physx::PxsCombineMaterials(x,y,out[i*3],out[i*3+1],out[i*3+2],flags,damping);
 }
}
extern "C" void project_many(int count,const float* input,float* output){
 for(int i=0;i<count;++i){
  const float* v=input+i*8;
  const FloatV totalImpulse0=v[0],totalImpulse1=v[1];
  const FloatV maxFrictionImpulse=v[2]*v[3],maxDynFrictionImpulse=v[2]*v[4],frictionScale=v[5];
  const FloatV appliedForce0=v[6],appliedForce1=v[7],zero=0;
  BoolV broken=false;
'''
    suffix='''
  output[i*5]=newAppliedForce0;output[i*5+1]=newAppliedForce1;output[i*5+2]=broken?1:0;
  output[i*5+3]=deltaF0;output[i*5+4]=deltaF1;
 }
}
'''
    bridge=target/'oracle.cpp';bridge.write_text(prefix+projection+suffix)
    library=target/'libmaterial_oracle.so'
    command=['c++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',str(bridge),
        '-I'+str(target),'-I'+str(upstream),'-o',str(library)]
    compiled=subprocess.run(command,capture_output=True,text=True)
    (target/'compile.log').write_text(compiled.stdout+compiled.stderr)
    if compiled.returncode:raise RuntimeError('Pinned PhysX scalar oracle compilation failed: '+compiled.stderr)
    oracle=ctypes.CDLL(str(library));pointer=ctypes.c_void_p
    oracle.combine_many.argtypes=[ctypes.c_int,pointer,pointer,pointer,pointer,pointer];oracle.combine_many.restype=None
    oracle.project_many.argtypes=[ctypes.c_int,pointer,pointer];oracle.project_many.restype=None
    return oracle,{'command':command,'bridge_sha256':digest(bridge),'facade_sha256':digest(target/'PxsMaterialCore.h'),
        'library_sha256':digest(library),'projection_source_sha256':digest(upstream/'DyTGSContactPrep.cpp'),
        'scope':'Exact pinned source execution with normal-material/zero-flag scalar data and SIMD arithmetic facades; not complete SDK/TGS'}


def combine(oracle,properties,modes,pairs):
    a=np.ascontiguousarray(properties[pairs[:,0]],dtype='float32');b=np.ascontiguousarray(properties[pairs[:,1]],dtype='float32')
    ma=np.ascontiguousarray(modes[pairs[:,0]],dtype='int32');mb=np.ascontiguousarray(modes[pairs[:,1]],dtype='int32')
    output=np.empty((len(pairs),3),dtype='float32')
    oracle.combine_many(len(pairs),a.ctypes.data,b.ctypes.data,ma.ctypes.data,mb.ctypes.data,output.ctypes.data)
    return output


def project(oracle,potential,normal,static,dynamic,scale,previous):
    inputs=np.ascontiguousarray(np.column_stack((potential,normal,static,dynamic,scale,previous)),dtype='float32')
    output=np.empty((len(inputs),5),dtype='float32');oracle.project_many(len(inputs),inputs.ctypes.data,output.ctypes.data)
    return output[:,:2],output[:,2],output[:,3:]
