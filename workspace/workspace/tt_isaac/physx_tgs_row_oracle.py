"""Pinned PhysX normal preparation/solve with original SIMD math and structs.

Articulation impulse responses are supplied as explicit dense spatial matrices.
That facade is not a replacement for independent mass/Jacobian validation or
the complete PhysX articulation/time integrator. Compliant contacts are rejected.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .storage import ROOT
from .decplm_parameter_world import digest
from .physx_patch_oracle import function

COMMIT='19542b61c4fee8e5aaa97f10455933488383d092'


def build(directory):
    repo=ROOT/'third_party/PhysX-5.4.2';source=repo/'physx/source/lowleveldynamics/src'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if commit!=COMMIT:raise ValueError('Pinned PhysX source commit changed')
    cpp=source/'DyTGSContactPrep.cpp';header=source/'DySolverConstraint1DStep.h'
    original=cpp.read_text();structures=header.read_text()
    target=Path(directory)/'cpp-oracle';target.mkdir(parents=True,exist_ok=True)
    prefix=r'''#include <cstdlib>
#include <cmath>
#include <algorithm>
#include "foundation/PxVecMath.h"
#include "geomutils/PxContactPoint.h"
#include "CmSpatialVector.h"
using namespace physx;using namespace physx::aos;
inline void store3(const Vec3V v,float* p){PxVec3 out;V3StoreU(v,out);p[0]=out.x;p[1]=out.y;p[2]=out.z;}
namespace physx {namespace Dy {
struct PxSolverConstraintDesc{static const unsigned RIGID_BODY=0xffff;};
struct ErrorAccumulator{
 void accumulateErrorLocal(const FloatV&,const FloatV&){};
 void accumulateErrorLocal(const FloatV&,const FloatV&,const FloatV&,const FloatV&){};
};
struct DenseArticulation {
 const float* matrix;
 void getImpulseResponse(unsigned,const Cm::SpatialVectorV& impulse,Cm::SpatialVectorV& out)const{
  float input[6],delta[6]{};store3(impulse.linear,input);store3(impulse.angular,input+3);
  for(int i=0;i<6;++i)for(int j=0;j<6;++j)delta[i]+=matrix[i*6+j]*input[j];
  out=Cm::SpatialVectorV(V3LoadU(delta),V3LoadU(delta+3));
 }
};
struct BodyData{float invMass;};
struct BodyInertia{PxMat33 sqrtInvInertia;};
struct SolverExtBodyStep {
 unsigned mLinkIndex=0;const DenseArticulation* mArticulation;
 const BodyData* mData=nullptr;const BodyInertia* mTxI=nullptr;
};
inline void computeCompliantContactCoefficientsTGS(const FloatV&,const FloatV&,const FloatV&,
 const FloatV&,const FloatV&,const BoolV&,const BoolV&,const BoolV&,FloatV&,FloatV&){std::abort();}
'''
    rows='\n'.join(function(structures,sig)+';' for sig in (
        'struct SolverContactPointStep\n','struct SolverContactPointStepExt :',
        'struct SolverContactFrictionStep\n','struct SolverContactFrictionStepExt :'))
    routines='\n'.join(function(original,sig) for sig in (
        'Cm::SpatialVectorV createImpulseResponseVector(',
        'FloatV getImpulseResponse(const SolverExtBodyStep& b0, const Cm::SpatialVectorV&',
        'static FloatV setupExtSolverContactStep(', 'static FloatV solveExtContactsStep('))
    ext_start=original.index('void setupFinalizeExtSolverContactsStep(')
    tangent_start=original.index('const FloatV orthoThreshold =',ext_start)
    tangent_end=original.index('const VecCrossV t0Cross =',tangent_start)
    tangent_source=original[tangent_start:tangent_end]
    row_start=original.index('{\n\t\t\t\t\t\tVec3V raXn = V3Cross(ra, t0Cross);',ext_start)
    friction_source=function(original[row_start:],'{')
    friction_prefix=r'''
struct OneContactPatch {unsigned start=0;};
struct OneCorrelation {OneContactPatch contactPatches[1];unsigned correlationListHeads[1]{0};};
static void frictionRows(const SolverExtBodyStep& b0,const SolverExtBodyStep& b1,
 const Vec3V normal,const Vec3V com0,const Vec3V com1,const Vec3V ra,const Vec3V rb,
 const Cm::SpatialVectorV& v0,const Cm::SpatialVectorV& v1,const PxContactPoint* buffer,const float* s,
 SolverContactFrictionStepExt* output){
 const Vec3V linVrel=V3Sub(v0.linear,v1.linear);const FloatV zero=FZero();
'''
    friction_between=r'''
 const Vec3V tangent1=V3Cross(normal,V3PrepareCross(t0));const Vec3V tangent0=t0;
 const Vec3V error=V3Sub(V3Add(ra,com0),V3Add(rb,com1));
 const Vec3V offsetSlop=V3Load(s[2]);const FloatV d0=FOne(),d1=FOne(),angD0=FOne(),angD1=FOne();
 const FloatV p8=FLoad(std::min(.8f,s[1])),cfm=FLoad(s[3]);
 const bool isKinematic0=s[6]!=0,isKinematic1=s[7]!=0;
 const PxReal frictionScale=s[5],invDtF32=1.f/s[0];const bool disableStrongFriction=s[4]!=0;
 const PxReal frictionBiasScale=disableStrongFriction?0.f:invDtF32*.8f;
 OneCorrelation c;unsigned i=0;
 for(unsigned direction=0;direction<2;++direction){
  t0=direction==0?tangent0:tangent1;const VecCrossV t0Cross=V3PrepareCross(t0);
  SolverContactFrictionStepExt* f0=output+direction;
'''
    friction_routine=friction_prefix+tangent_source+friction_between+friction_source+'\n}\n}\n'
    solve_start=original.index('void solveExtContactStep(')
    loop=function(original[solve_start:],'for (PxU32 i = 0; i<numFrictionPairs; i += 2)')
    friction_iteration=r'''
static BoolV frictionIteration(SolverContactFrictionStepExt* frictions,Vec3V& linVel0,Vec3V& angVel0,
 Vec3V& linVel1,Vec3V& angVel1,const Vec3V& relMotion,const Vec3V& angDelta0,const Vec3V& angDelta1,
 const FloatV& maxFrictionImpulse,const FloatV& maxDynFrictionImpulse,const FloatV& elapsedTime,BoolV broken){
 const FloatV zero=FZero();const PxU32 numFrictionPairs=2;ErrorAccumulator* contactErrorAccumulator=nullptr;
 ErrorAccumulator error;Vec3V li0=V3Zero(),li1=V3Zero(),ai0=V3Zero(),ai1=V3Zero();
'''+loop+'\nreturn broken;\n}\n'
    bridge=r'''
}} // original namespace
using namespace physx::Dy;
PxVec3 pv(const float* p){return PxVec3(p[0],p[1],p[2]);}
void pack(const SolverContactPointStepExt& c,float* out){
 out[0]=c.raXnI.x;out[1]=c.raXnI.y;out[2]=c.raXnI.z;out[3]=c.separation;
 out[4]=c.rbXnI.x;out[5]=c.rbXnI.y;out[6]=c.rbXnI.z;out[7]=c.velMultiplier;
 out[8]=c.targetVelocity;out[9]=c.biasCoefficient;out[10]=c.recipResponse;out[11]=c.maxImpulse;
 store3(c.linDeltaVA,out+12);store3(c.angDeltaVA,out+15);
 store3(c.linDeltaVB,out+18);store3(c.angDeltaVB,out+21);
}
void unpack(const float* v,SolverContactPointStepExt& c){
 c.raXnI=pv(v);c.separation=v[3];c.rbXnI=pv(v+4);c.velMultiplier=v[7];
 c.targetVelocity=v[8];c.biasCoefficient=v[9];c.recipResponse=v[10];c.maxImpulse=v[11];
 c.linDeltaVA=V3LoadU(v+12);c.angDeltaVA=V3LoadU(v+15);
 c.linDeltaVB=V3LoadU(v+18);c.angDeltaVB=V3LoadU(v+21);
}
void unpackFriction(const float* v,float applied,SolverContactFrictionStepExt& f){
 f.normalXYZ_ErrorW=V4SetW(Vec4V_From_Vec3V(V3LoadU(v)),FLoad(v[9]));
 f.raXnI_targetVelW=V4SetW(Vec4V_From_Vec3V(V3LoadU(v+3)),FLoad(v[10]));
 f.rbXnI_velMultiplierW=V4SetW(Vec4V_From_Vec3V(V3LoadU(v+6)),FLoad(v[11]));
 f.biasScale=v[12];f.frictionScale=v[13];f.appliedForce=applied;
 f.linDeltaVA=V3LoadU(v+14);f.angDeltaVA=V3LoadU(v+17);f.linDeltaVB=V3LoadU(v+20);f.angDeltaVB=V3LoadU(v+23);
}
extern "C" void normal_prepare_many(int count,const float* contacts,const float* coms,const float* velocities,
 const float* responses,const float* settings,float* output){
 for(int i=0;i<count;++i){
  const float* v=contacts+i*13;const float* p=coms+i*6;const float* vel=velocities+i*12;const float* s=settings+i*8;
  DenseArticulation da{responses+i*72},db{responses+i*72+36};SolverExtBodyStep a,b;a.mArticulation=&da;b.mArticulation=&db;
  PxContactPoint c{};c.point=pv(v);c.normal=pv(v+3);c.separation=v[6];c.targetVel=pv(v+9);c.maxImpulse=v[12];
  SolverContactPointStepExt row{};const FloatV one=FOne();
  const Vec3V normal=V3LoadU(v+3);Cm::SpatialVectorV va(V3LoadU(vel),V3LoadU(vel+3)),vb(V3LoadU(vel+6),V3LoadU(vel+9));
  FloatV initial=setupExtSolverContactStep(a,b,one,one,one,one,V3LoadU(p),V3LoadU(p+3),normal,
   FLoad(1.f/s[0]),FLoad(std::min(.8f,s[2])/s[1]),FLoad(1.f/s[1]),FLoad(s[0]),FLoad(s[1]),
   FLoad(v[7]),FLoad(v[8]),FZero(),BFFFF(),FLoad(s[3]),c,row,FZero(),s[6]!=0,s[7]!=0,FLoad(s[4]),
   va,vb,V3Load(s[5]),V3Dot(va.linear,normal),V3Dot(vb.linear,normal));
  pack(row,output+i*25);FStore(initial,output+i*25+24);
 }
}
extern "C" void normal_step_many(int count,const float* rows,const float* normals,const float* velocities,
 const float* motions,const float* previous,const float* settings,float* output){
 for(int i=0;i<count;++i){
  SolverContactPointStepExt row{};unpack(rows+i*25,row);const float* v=velocities+i*12;const float* m=motions+i*12;
  Vec3V la=V3LoadU(v),aa=V3LoadU(v+3),lb=V3LoadU(v+6),ab=V3LoadU(v+9);
  Vec3V li0=V3Zero(),ai0=V3Zero(),li1=V3Zero(),ai1=V3Zero();float applied=previous[i];const float* s=settings+i*3;
  solveExtContactsStep(&row,1,V3LoadU(normals+i*3),la,aa,lb,ab,li0,ai0,li1,ai1,
   V3LoadU(m),V3LoadU(m+6),V3LoadU(m+3),V3LoadU(m+9),FLoad(s[0]),&applied,FLoad(s[1]),FLoad(s[2]),nullptr);
  float* o=output+i*14;store3(la,o);store3(aa,o+3);store3(lb,o+6);store3(ab,o+9);
  o[12]=applied;o[13]=applied-previous[i];
 }
}
extern "C" void friction_prepare_many(int count,const float* normals,const float* coms,const float* levers,
 const float* velocities,const float* responses,const float* targets,const float* settings,float* output){
 for(int i=0;i<count;++i){
  const float* vel=velocities+i*12;const float* p=coms+i*6;const float* r=levers+i*6;const float* s=settings+i*8;
  DenseArticulation da{responses+i*72},db{responses+i*72+36};SolverExtBodyStep a,b;a.mArticulation=&da;b.mArticulation=&db;
  Cm::SpatialVectorV va(V3LoadU(vel),V3LoadU(vel+3)),vb(V3LoadU(vel+6),V3LoadU(vel+9));
  SolverContactFrictionStepExt rows[2]{};PxContactPoint contact{};contact.targetVel=pv(targets+i*3);
  frictionRows(a,b,V3LoadU(normals+i*3),V3LoadU(p),V3LoadU(p+3),V3LoadU(r),V3LoadU(r+3),va,vb,&contact,s,rows);
  for(int j=0;j<2;++j){const auto& f=rows[j];float* o=output+(i*2+j)*26;
   store3(Vec3V_From_Vec4V(f.normalXYZ_ErrorW),o);store3(Vec3V_From_Vec4V(f.raXnI_targetVelW),o+3);
   store3(Vec3V_From_Vec4V(f.rbXnI_velMultiplierW),o+6);
   FStore(V4GetW(f.normalXYZ_ErrorW),o+9);FStore(V4GetW(f.raXnI_targetVelW),o+10);
   FStore(V4GetW(f.rbXnI_velMultiplierW),o+11);o[12]=f.biasScale;o[13]=f.frictionScale;
   store3(f.linDeltaVA,o+14);store3(f.angDeltaVA,o+17);store3(f.linDeltaVB,o+20);store3(f.angDeltaVB,o+23);
  }
 }
}
extern "C" void friction_step_many(int count,const float* rows,const float* velocities,const float* motions,
 const float* previous,const float* coefficients,const float* elapsed,const float* previousBroken,float* output){
 for(int i=0;i<count;++i){
  SolverContactFrictionStepExt f[2]{};for(int j=0;j<2;++j)unpackFriction(rows+(i*2+j)*26,previous[i*2+j],f[j]);
  const float* v=velocities+i*12;const float* m=motions+i*12;const float* c=coefficients+i*3;
  Vec3V la=V3LoadU(v),aa=V3LoadU(v+3),lb=V3LoadU(v+6),ab=V3LoadU(v+9);
  BoolV broken=frictionIteration(f,la,aa,lb,ab,V3Sub(V3LoadU(m),V3LoadU(m+6)),V3LoadU(m+3),V3LoadU(m+9),
    FLoad(c[0]*c[1]),FLoad(c[0]*c[2]),FLoad(elapsed[i]),BLoad(previousBroken[i]!=0));
  float* o=output+i*17;store3(la,o);store3(aa,o+3);store3(lb,o+6);store3(ab,o+9);
  o[12]=f[0].appliedForce;o[13]=f[1].appliedForce;o[14]=BAllEqTTTT(broken)?1:0;
  o[15]=o[12]-previous[i*2];o[16]=o[13]-previous[i*2+1];
 }
}
'''
    file=target/'oracle.cpp';file.write_text(prefix+rows+routines+friction_routine+friction_iteration+bridge)
    library=target/'libtgs_row_oracle.so'
    include=[repo/'physx/include',repo/'physx/source/common/src']
    command=['c++','-std=c++17','-O2','-DNDEBUG','-ffp-contract=off','-fPIC','-shared',str(file),
             *['-I'+str(p) for p in include],'-o',str(library)]
    result=subprocess.run(command,capture_output=True,text=True)
    (target/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Original SIMD TGS row oracle build failed: '+result.stderr)
    lib=ctypes.CDLL(str(library));p=ctypes.c_void_p
    lib.normal_prepare_many.argtypes=[ctypes.c_int,p,p,p,p,p,p];lib.normal_prepare_many.restype=None
    lib.normal_step_many.argtypes=[ctypes.c_int,p,p,p,p,p,p,p];lib.normal_step_many.restype=None
    lib.friction_prepare_many.argtypes=[ctypes.c_int]+[p]*8;lib.friction_prepare_many.restype=None
    lib.friction_step_many.argtypes=[ctypes.c_int]+[p]*8;lib.friction_step_many.restype=None
    # Header closure is sealed, including real SIMD helpers rather than a
    # hand-copied scalar approximation of their arithmetic.
    dependencies=[cpp,header,repo/'physx/source/common/src/CmSpatialVector.h']
    dependencies.extend(repo/'physx'/name for name in (
        'source/lowlevel/api/include/PxvDynamics.h','source/lowlevel/api/include/PxsMaterialCore.h',
        'source/lowleveldynamics/src/DyFeatherstoneArticulation.cpp',
        'source/lowleveldynamics/src/DyFeatherstoneForwardDynamic.cpp',
        'source/simulationcontroller/src/ScShapeInteraction.cpp','source/simulationcontroller/src/ScScene.cpp'))
    dependencies.extend((repo/'physx/include').rglob('*.h'))
    return lib,dict(commit=commit,command=command,bridge_sha256=digest(file),library_sha256=digest(library),
        source_sha256={str(p):digest(p) for p in dependencies},
        scope='Unchanged setup/normal solve and original SIMD math/row structs; explicit dense articulation impulse-response facade, not full SDK integration')


def prepare(lib,contacts,com,velocity,responses,settings):
    args=[np.ascontiguousarray(x,np.float32) for x in (contacts,com,velocity,responses,settings)]
    n=len(args[0]);shapes=[(n,13),(n,2,3),(n,2,6),(n,2,6,6),(n,8)]
    if any(a.shape!=s or not np.isfinite(a).all() for a,s in zip(args,shapes)) or np.any(args[0][:,8]<0):
        raise ValueError('Invalid or unsupported compliant row inputs')
    output=np.empty((n,25),np.float32)
    lib.normal_prepare_many(n,*[a.ctypes.data for a in args],output.ctypes.data)
    return output


def step(lib,rows,normals,velocity,motion,previous,settings):
    args=[np.ascontiguousarray(x,np.float32) for x in (rows,normals,velocity,motion,previous,settings)]
    n=len(rows);shapes=[(n,25),(n,3),(n,2,6),(n,2,6),(n,),(n,3)]
    if any(a.shape!=s or not np.isfinite(a).all() for a,s in zip(args,shapes)):raise ValueError('Invalid row iteration inputs')
    output=np.empty((n,14),np.float32)
    lib.normal_step_many(n,*[a.ctypes.data for a in args],output.ctypes.data)
    return output[:,:12].reshape(n,2,6),output[:,12],output[:,13]


def friction(lib,normal,com,lever,velocity,responses,target_velocity,settings):
    args=[np.ascontiguousarray(x,np.float32) for x in (normal,com,lever,velocity,responses,target_velocity,settings)]
    n=len(normal);shapes=[(n,3),(n,2,3),(n,2,3),(n,2,6),(n,2,6,6),(n,3),(n,8)]
    if any(a.shape!=s or not np.isfinite(a).all() for a,s in zip(args,shapes)):raise ValueError('Invalid friction row inputs')
    output=np.empty((n,2,26),np.float32)
    lib.friction_prepare_many(n,*[a.ctypes.data for a in args],output.ctypes.data)
    return output


def friction_step(lib,rows,velocity,motion,previous,coefficients,elapsed,previous_broken):
    args=[np.ascontiguousarray(x,np.float32) for x in (rows,velocity,motion,previous,coefficients,elapsed,previous_broken)]
    n=len(rows);shapes=[(n,2,26),(n,2,6),(n,2,6),(n,2),(n,3),(n,),(n,)]
    if any(a.shape!=s or not np.isfinite(a).all() for a,s in zip(args,shapes)):raise ValueError('Invalid friction iteration inputs')
    output=np.empty((n,17),np.float32)
    lib.friction_step_many(n,*[a.ctypes.data for a in args],output.ctypes.data)
    return output[:,:12].reshape(n,2,6),output[:,12:14],output[:,14],output[:,15:17]
