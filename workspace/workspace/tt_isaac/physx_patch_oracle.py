"""Run unchanged pinned PhysX patch routines through scalar math/data facades.

This is a source algorithm oracle, not the complete SDK or its binary ABI.
Original routines, headers, facade, command and hashes are retained for review.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .storage import read_json
from .decplm_parameter_world import digest
from .physx_friction_patches import Patch


def function(source, signature):
    start = source.index(signature)
    brace = source.index('{', start)
    depth = 1; end = brace + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}'); end += 1
    return source[start:end]


def build(directory):
    directory = Path(directory); upstream = directory/'upstream-physx-5.4.2'
    records = read_json(upstream/'sources.json')
    for name, record in records.items():
        if digest(upstream/name) != record['sha256']: raise ValueError('Pinned patch source changed: '+name)
    target = directory/'cpp-oracle'; target.mkdir(parents=True, exist_ok=True)
    # Foundational scalar facades only. Patch fields and patch-buffer layout
    # declarations come from the unchanged original headers below.
    facade = r'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <cfloat>
#define PX_FORCE_INLINE inline
#define PX_RESTRICT
#define PX_ALIGN(n,x) x
#define PX_ASSERT(x) assert(x)
#define PX_COMPILE_TIME_ASSERT(x) static_assert(x)
#define PX_OFFSET_OF(t,x) offsetof(t,x)
#include <cstddef>
namespace physx {
using PxReal=float;using PxU32=uint32_t;using PxU16=uint16_t;using PxU8=uint8_t;
inline PxU16 PxTo16(PxU32 x){return PxU16(x);}
inline float PxAbs(float x){return std::abs(x);}
inline void PxPrefetchLine(const void*,int=0){}
inline void PxMemCopy(void* a,const void* b,size_t n){std::memcpy(a,b,n);}
struct PxVec3 {
 float x=0,y=0,z=0;
 PxVec3()=default;explicit PxVec3(float s):x(s),y(s),z(s){}
 PxVec3(float a,float b,float c):x(a),y(b),z(c){}
 PxVec3 operator+(PxVec3 b)const{return {x+b.x,y+b.y,z+b.z};}
 PxVec3 operator-(PxVec3 b)const{return {x-b.x,y-b.y,z-b.z};}
 PxVec3 operator*(float s)const{return {x*s,y*s,z*s};}
 float dot(PxVec3 b)const{return x*b.x+y*b.y+z*b.z;}
 PxVec3 cross(PxVec3 b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 float magnitudeSquared()const{return dot(*this);}
};
struct PxQuat {
 float x=0,y=0,z=0,w=1;
 PxQuat()=default;PxQuat(float a,float b,float c,float d):x(a),y(b),z(c),w(d){}
 PxQuat getConjugate()const{return {-x,-y,-z,w};}
 PxQuat operator*(PxQuat b)const{
  PxVec3 a3{x,y,z},b3{b.x,b.y,b.z};PxVec3 v=b3*w+a3*b.w+a3.cross(b3);
  return {v.x,v.y,v.z,w*b.w-a3.dot(b3)};
 }
 PxVec3 rotate(PxVec3 v)const{PxVec3 q{x,y,z};PxVec3 t=q.cross(v)*2.f;return v+t*w+q.cross(t);}
};
struct PxTransform {
 PxVec3 p;PxQuat q;
 PxVec3 rotate(PxVec3 v)const{return q.rotate(v);}
 PxVec3 rotateInv(PxVec3 v)const{return q.getConjugate().rotate(v);}
 PxVec3 transform(PxVec3 v)const{return p+rotate(v);}
 PxVec3 transformInv(PxVec3 v)const{return rotateInv(v-p);}
 PxTransform transformInv(const PxTransform& b)const{return {transformInv(b.p),q.getConjugate()*b.q};}
};
struct PxBounds3 {
 PxVec3 minimum,maximum;
 void setEmpty(){minimum=PxVec3(FLT_MAX/4);maximum=PxVec3(-FLT_MAX/4);}
 void include(const PxBounds3& b){
  minimum={std::min(minimum.x,b.minimum.x),std::min(minimum.y,b.minimum.y),std::min(minimum.z,b.minimum.z)};
  maximum={std::max(maximum.x,b.maximum.x),std::max(maximum.y,b.maximum.y),std::max(maximum.z,b.maximum.z)};
 }
 PxVec3 getDimensions()const{return maximum-minimum;}
};
struct PxContactPoint {PxVec3 point,normal;float separation,staticFriction,dynamicFriction,restitution;PxU8 materialFlags;};
struct PxContactBuffer {static const unsigned MAX_CONTACTS=64;};
struct PxMaterialFlag{enum Enum{eDISABLE_STRONG_FRICTION=2};};
namespace aos {
using Vec4V=PxVec3;
inline Vec4V V4LoadA(const float* p){return {p[0],p[1],p[2]};}
inline Vec4V V4Min(Vec4V a,Vec4V b){return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};}
inline Vec4V V4Max(Vec4V a,Vec4V b){return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};}
inline void StoreBounds(PxBounds3& b,Vec4V lo,Vec4V hi){b.minimum=lo;b.maximum=hi;}
}
}
'''
    (target/'facade.h').write_text(facade)
    for name in ('foundation/PxSimpleTypes.h','foundation/PxVec3.h','foundation/PxTransform.h',
                 'foundation/PxBounds3.h','foundation/PxIntrinsics.h','geomutils/PxContactBuffer.h','PxvConfig.h'):
        path = target/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('#pragma once\n')
    original = (upstream/'DyFrictionCorrelation.cpp').read_text()
    prep = (upstream/'DyContactPrepShared.h').read_text()
    shared = (upstream/'PxcNpContactPrepShared.h').read_text()
    same_normal = next(line for line in shared.splitlines() if line.startswith('static const PxReal PXC_SAME_NORMAL'))
    routines = '\n'.join(function(original, signature) for signature in (
        'static PX_FORCE_INLINE void initContactPatch', 'bool createContactPatches',
        'static PX_FORCE_INLINE void initFrictionPatch', 'bool correlatePatches', 'void growPatches'))
    routines += '\n'+'\n'.join(function(prep, signature) for signature in (
        'PX_FORCE_INLINE bool pointsAreClose', 'PX_FORCE_INLINE bool isSeparated', 'inline bool getFrictionPatches'))
    prefix = '#include "facade.h"\n#include "DyCorrelationBuffer.h"\nusing namespace physx;using namespace physx::aos;\nnamespace physx {namespace Dy {\n'
    bridge = r'''
}} // source namespaces
using namespace physx::Dy;
PxVec3 vec(const float* p){return {p[0],p[1],p[2]};}
void put(float* p,PxVec3 v){p[0]=v.x;p[1]=v.y;p[2]=v.z;}
void unpack(FrictionPatch& p,const float* v){
 p.broken=PxU8(v[0]);p.materialFlags=PxU8(v[1]);p.anchorCount=PxU16(v[2]);
 p.staticFriction=v[3];p.dynamicFriction=v[4];p.restitution=v[5];
 p.body0Normal=vec(v+6);p.body1Normal=vec(v+9);
 for(int j=0;j<2;++j){p.body0Anchors[j]=vec(v+12+j*3);p.body1Anchors[j]=vec(v+18+j*3);}
 p.relativeQuat={v[24],v[25],v[26],v[27]};
}
extern "C" void prepare_patch(int n,const float* data,const float* poses,int nc,const float* cache,
 const float* settings,float* output,int* membership,int* meta){
 CorrelationBuffer c{};PxContactPoint contacts[64]{};FrictionPatch old[64]{};
 for(int i=0;i<n;++i){const float* v=data+i*11;auto& p=contacts[i];p.point=vec(v);p.normal=vec(v+3);
  p.separation=v[6];p.staticFriction=v[7];p.dynamicFriction=v[8];p.restitution=v[9];p.materialFlags=PxU8(v[10]);}
 for(int i=0;i<nc;++i)unpack(old[i],cache+i*28);
 PxTransform a{vec(poses),{poses[3],poses[4],poses[5],poses[6]}};
 PxTransform b{vec(poses+7),{poses[10],poses[11],poses[12],poses[13]}};
 bool overflow=false;unsigned reused=0;
 if(n){
  if(!settings[3])overflow=!getFrictionPatches(c,reinterpret_cast<PxU8*>(old),nc,a,b,settings[0]);
  reused=c.frictionPatchCount;
  overflow=!createContactPatches(c,contacts,n,PXC_SAME_NORMAL)||overflow;
  overflow=correlatePatches(c,contacts,a,b,PXC_SAME_NORMAL,0,0)||overflow;
  growPatches(c,contacts,a,b,0,settings[1]+settings[2]);
 }
 for(int i=0;i<n;++i)membership[i]=-1;
 for(unsigned i=0;i<c.frictionPatchCount;++i){
  const auto& p=c.frictionPatches[i];float* v=output+i*41;
  v[0]=p.broken;v[1]=p.materialFlags;v[2]=p.anchorCount;v[3]=p.staticFriction;v[4]=p.dynamicFriction;v[5]=p.restitution;
  put(v+6,p.body0Normal);put(v+9,p.body1Normal);
  for(unsigned j=0;j<p.anchorCount;++j){put(v+12+j*3,p.body0Anchors[j]);put(v+18+j*3,p.body1Anchors[j]);}
  v[24]=p.relativeQuat.x;v[25]=p.relativeQuat.y;v[26]=p.relativeQuat.z;v[27]=p.relativeQuat.w;
  put(v+28,c.frictionPatchWorldNormal[i]);v[31]=float(c.frictionPatchContactCounts[i]);
  v[32]=c.contactID[i][0];v[33]=c.contactID[i][1];
  put(v+34,c.patchBounds[i].minimum);put(v+37,c.patchBounds[i].maximum);v[40]=float(c.correlationListHeads[i]);
  for(unsigned head=c.correlationListHeads[i];head!=CorrelationBuffer::LIST_END;head=c.contactPatches[head].next){
   auto& cp=c.contactPatches[head];for(unsigned j=cp.start;j<cp.start+cp.count;++j)membership[j]=int(i);
  }
 }
 meta[0]=int(c.frictionPatchCount);meta[1]=int(c.contactPatchCount);meta[2]=int(overflow);meta[3]=int(reused);
}
'''
    cpp = target/'oracle.cpp'; cpp.write_text(prefix+same_normal+'\n'+routines+bridge)
    library = target/'libpatch_oracle.so'
    command = ['c++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',str(cpp),
               '-I'+str(target),'-I'+str(upstream),'-o',str(library)]
    result = subprocess.run(command, capture_output=True, text=True)
    (target/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode: raise RuntimeError('Original patch oracle compilation failed: '+result.stderr)
    lib = ctypes.CDLL(str(library)); p = ctypes.c_void_p
    lib.prepare_patch.argtypes = [ctypes.c_int,p,p,ctypes.c_int,p,p,p,p,p]; lib.prepare_patch.restype = None
    return lib, dict(command=command, facade_sha256=digest(target/'facade.h'), bridge_sha256=digest(cpp),
                     library_sha256=digest(library), source_sha256={name:record['sha256'] for name,record in records.items()},
                     scope='Unchanged pinned patch routines/headers over scalar foundational facades; not complete SDK/TGS')


def prepare(oracle, contacts, poses, previous=(), *, correlation_distance=.025,
            friction_offset=.04, rest_distance=0., disable_strong=False):
    contacts = np.ascontiguousarray(contacts, dtype=np.float32); poses = np.ascontiguousarray(poses, dtype=np.float32)
    if contacts.ndim != 2 or contacts.shape[1] != 11 or len(contacts)>64 or len(previous)>64 or poses.shape!=(2,7):
        raise ValueError('Invalid oracle capacity/shape')
    cache = np.ascontiguousarray([p.values for p in previous], dtype=np.float32).reshape(-1,28)
    settings = np.array([correlation_distance,friction_offset,rest_distance,disable_strong], np.float32)
    output = np.zeros((32,41),np.float32); membership = np.full(len(contacts),-1,np.int32); meta = np.zeros(4,np.int32)
    oracle.prepare_patch(len(contacts),contacts.ctypes.data,poses.ctypes.data,len(cache),cache.ctypes.data,
                         settings.ctypes.data,output.ctypes.data,membership.ctypes.data,meta.ctypes.data)
    packed = output[:meta[0]].copy()
    cookie = [Patch(row[:28].copy()) for row in packed if row[31]]
    return dict(packed=packed,membership=membership,contact_patch_count=int(meta[1]),overflow=bool(meta[2]),
                reused=int(meta[3]),cookie=cookie)
