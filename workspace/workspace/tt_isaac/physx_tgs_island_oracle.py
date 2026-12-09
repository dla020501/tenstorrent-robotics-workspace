"""Source SIMD contact-manager solve and original articulation joint helpers.

The source row routines are unchanged. The generalized propagation/sweep is
the adapter's chosen order, independently solved with the full C mass matrix;
it is not a claim about PhysX's complete recursive articulation scheduling.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .storage import ROOT
from .decplm_parameter_world import digest
from .physx_patch_oracle import function
from . import physx_tgs_row_oracle as row_oracle


def build(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    _,base=row_oracle.build(directory/'source-rows')
    original_bridge=directory/'source-rows/cpp-oracle/oracle.cpp'
    repo=ROOT/'third_party/PhysX-5.4.2';source=repo/'physx/source/lowleveldynamics/shared/DyCpuGpuArticulation.h'
    text=source.read_text()
    helpers=function(text,'struct ArticulationImplicitDriveDesc')+';\n'
    helpers+='\n'.join(function(text,sig) for sig in (
        'PX_CUDA_CALLABLE PX_FORCE_INLINE ArticulationImplicitDriveDesc computeImplicitDriveParamsForceDrive',
        'PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal computeDriveImpulse',
        'PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal computeLimitImpulse'))
    prefix='#include <vector>\n#include "foundation/PxMath.h"\n#include "'+str(original_bridge)+'"\nnamespace physx {namespace Dy {\n'
    bridge=r'''
}}
extern "C" void manager_solve(const float* velocity,const float* normalRows,const float* normals,const float* normalValid,
 const float* frictionRows,const float* frictionValid,const float* coefficients,const float* minNormal,
 const float* previousNormal,const float* previousFriction,const float* motion,const float* settings,float* output){
 Vec3V va=V3LoadU(velocity),wa=V3LoadU(velocity+3),vb=V3LoadU(velocity+6),wb=V3LoadU(velocity+9);
 Vec3V li0=V3Zero(),ai0=V3Zero(),li1=V3Zero(),ai1=V3Zero();
 for(int p=0;p<4;++p){
  SolverContactPointStepExt rows[4]{};float forces[4]{};int slot[4]{},count=0;
  for(int j=0;j<4;++j){int id=p*4+j;output[id]=previousNormal[id];if(normalValid[id]){
   unpack(normalRows+id*25,rows[count]);forces[count]=previousNormal[id];slot[count++]=j;}}
  float accumulated=0;
  if(count){FloatV value=solveExtContactsStep(rows,count,V3LoadU(normals+(p*4+slot[0])*3),va,wa,vb,wb,li0,ai0,li1,ai1,
   V3LoadU(motion),V3LoadU(motion+6),V3LoadU(motion+3),V3LoadU(motion+9),FLoad(settings[p*3]),forces,
   FLoad(settings[p*3+1]),FLoad(settings[p*3+2]),nullptr);FStore(value,&accumulated);}
  for(int j=0;j<count;++j)output[p*4+slot[j]]=forces[j];
  accumulated=std::max(accumulated,minNormal[p]);BoolV broken=BFFFF();
  for(int anchor=0;anchor<2;++anchor){
   int id=p*2+anchor;float* force=output+16+id*2;
   force[0]=previousFriction[id*2];force[1]=previousFriction[id*2+1];
   if(!frictionValid[id])continue;
   SolverContactFrictionStepExt f[2]{};
   for(int j=0;j<2;++j)unpackFriction(frictionRows+(id*2+j)*26,force[j],f[j]);
   broken=frictionIteration(f,va,wa,vb,wb,V3Sub(V3LoadU(motion),V3LoadU(motion+6)),V3LoadU(motion+3),V3LoadU(motion+9),
    FLoad(accumulated*coefficients[p*2]),FLoad(accumulated*coefficients[p*2+1]),FLoad(settings[p*3+2]),broken);
   for(int j=0;j<2;++j){float change=f[j].appliedForce-force[j];force[j]=f[j].appliedForce;
    const float* r=frictionRows+(id*2+j)*26;
    li0=V3ScaleAdd(V3LoadU(r),FLoad(change),li0);ai0=V3ScaleAdd(V3LoadU(r+3),FLoad(change),ai0);
    li1=V3ScaleAdd(V3LoadU(r),FLoad(change),li1);ai1=V3ScaleAdd(V3LoadU(r+6),FLoad(change),ai1);
   }
  }
  output[32+p]=BAllEqTTTT(broken)?1.f:0.f;
 }
 store3(li0,output+36);store3(ai0,output+39);store3(V3Neg(li1),output+42);store3(V3Neg(ai1),output+45);
 store3(va,output+48);store3(wa,output+51);store3(vb,output+54);store3(wb,output+57);
}
extern "C" void joint_sweep(int nv,int count,const int* dofs,const float* velocity,const float* invMass,
 const float* descriptors,const float* caps,const float* speeds,const float* errorLow,const float* errorHigh,
 const float* reciprocal,const float* deltaPos,const float* previousDrive,const float* previousLow,const float* previousHigh,
 const float* settings,float* output){
 std::vector<float> v(velocity,velocity+nv);float* drives=output+nv;float* low=drives+count;float* high=low+count;
 float* impulse=high+count;float* speedImpulse=impulse+nv;for(int j=0;j<nv;++j)impulse[j]=0;
 for(int i=0;i<count;++i){
  int dof=dofs[i];const float* d=descriptors+i*5;
  ArticulationImplicitDriveDesc desc(d[0],d[1],d[2],d[3],d[4]);float unit=invMass[dof*nv+dof];float jointV=v[dof];
  float raw=settings[3]?previousDrive[i]:computeDriveImpulse(previousDrive[i],jointV,deltaPos[i],settings[2],desc);
  float drive=PxClamp(raw,-caps[i],caps[i]);float dDrive=drive-previousDrive[i];jointV+=dDrive*unit;
  low[i]=previousLow[i];high[i]=previousHigh[i];
  float dLimit=computeLimitImpulse(settings[0],1.f/settings[0],settings[3]!=0,unit,reciprocal[i],settings[1],
    errorLow[i],errorHigh[i],deltaPos[i],low[i],high[i],jointV);
  float dSpeed=PxAbs(jointV)>speeds[i]?(PxClamp(jointV,-speeds[i],speeds[i])-jointV)*reciprocal[i]:0;
  float change=dDrive+dLimit+dSpeed;drives[i]=drive;speedImpulse[i]=dSpeed;impulse[dof]+=change;
  for(int j=0;j<nv;++j)v[j]+=invMass[j*nv+dof]*change;
 }
 for(int j=0;j<nv;++j)output[j]=v[j];
}
extern "C" void drive_params(int count,const float* values,float* output){
 for(int i=0;i<count;++i){const float* v=values+i*7;
  auto d=computeImplicitDriveParamsForceDrive(v[0],v[1],v[2],v[3],v[4],v[5],v[6],true);
  float* o=output+i*5;o[0]=d.driveTargetVelPlusInitialBias;o[1]=d.driveBiasCoefficient;o[2]=d.driveVelMultiplier;
  o[3]=d.driveImpulseMultiplier;o[4]=d.driveTargetPosBias;
 }
}
'''
    file=directory/'oracle.cpp';file.write_text(prefix+helpers+bridge)
    library=directory/'libtgs_island_oracle.so'
    command=['c++','-std=c++17','-O2','-DNDEBUG','-ffp-contract=off','-fPIC','-shared',str(file),
             '-I'+str(repo/'physx/include'),'-I'+str(repo/'physx/source/common/src'),'-o',str(library)]
    result=subprocess.run(command,capture_output=True,text=True);(directory/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Source contact-manager/joint oracle failed: '+result.stderr)
    lib=ctypes.CDLL(str(library));p=ctypes.c_void_p
    lib.manager_solve.argtypes=[p]*13;lib.manager_solve.restype=None
    lib.joint_sweep.argtypes=[ctypes.c_int,ctypes.c_int]+[p]*15;lib.joint_sweep.restype=None
    lib.drive_params.argtypes=[ctypes.c_int,p,p];lib.drive_params.restype=None
    return lib,dict(command=command,bridge_sha256=digest(file),library_sha256=digest(library),
        source_rows=base,joint_source_sha256={str(source):digest(source)},
        scope='Original SIMD contact routines and original drive/limit helpers; adapter generalized propagation/order, not complete SDK recursive articulation')


def manager(lib,qvel,mass,jacobian,normal_rows,normals,normal_valid,friction_rows,friction_valid,coefficients,min_normal,
            normal_impulses,friction_impulses,motion,settings):
    velocity=np.einsum('bin,n->bi',jacobian,qvel)
    arrays=[np.ascontiguousarray(x,np.float32) for x in (velocity,normal_rows,normals,normal_valid,friction_rows,friction_valid,
        coefficients,min_normal,normal_impulses,friction_impulses,motion,settings)]
    out=np.empty(60,np.float32);lib.manager_solve(*[a.ctypes.data for a in arrays],out.ctypes.data)
    spatial=out[36:48].reshape(2,6).copy();generalized=np.einsum('bin,bi->n',jacobian.astype(np.float64),spatial)
    new_velocity=qvel.astype(np.float64)+np.linalg.solve(mass.astype(np.float64),generalized)
    return new_velocity,out[:16].reshape(4,4),out[16:32].reshape(4,2,2),out[32:36],generalized,spatial,out[48:60].reshape(2,6)


def joint(lib,model,qvel,inverse_mass,descriptor,drive_cap,maximum_speed,error_low,error_high,reciprocal,delta_position,
          drive_previous,limit_low,limit_high,settings):
    joints=np.flatnonzero(np.asarray(model.jnt_type)==3);dofs=np.ascontiguousarray(model.jnt_dofadr[joints],np.int32)
    arrays=[np.ascontiguousarray(x,np.float32) for x in (qvel,inverse_mass,descriptor,drive_cap,maximum_speed,error_low,error_high,
        reciprocal,delta_position,drive_previous,limit_low,limit_high,settings)]
    output=np.empty(model.nv*2+len(joints)*4,np.float32)
    lib.joint_sweep(model.nv,len(joints),dofs.ctypes.data,*[a.ctypes.data for a in arrays],output.ctypes.data)
    n=model.nv;j=len(joints)
    return output[:n],output[n:n+j],output[n+j:n+2*j],output[n+2*j:n+3*j],output[n+3*j:2*n+3*j],output[2*n+3*j:]


def drive(lib,values):
    values=np.ascontiguousarray(values,np.float32)
    if values.ndim!=2 or values.shape[1]!=7:raise ValueError('Expected stiffness,damping,subdt,totaldt,response,error,targetvelocity')
    output=np.empty((len(values),5),np.float32);lib.drive_params(len(values),values.ctypes.data,output.ctypes.data)
    return output
