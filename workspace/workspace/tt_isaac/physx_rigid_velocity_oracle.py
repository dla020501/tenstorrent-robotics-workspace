"""Unchanged pinned rigid unconstrained-velocity helper with real SDK math."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np

from .storage import ROOT
from .decplm_parameter_world import digest
from .physx_patch_oracle import function


def build(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    sdk=ROOT/'third_party/PhysX-5.4.2/physx'
    source=sdk/'source/lowleveldynamics/src/DyBodyCoreIntegrator.h'
    original=function(source.read_text(),'PX_FORCE_INLINE void bodyCoreComputeUnconstrainedVelocity')
    file=directory/'oracle.cpp'
    file.write_text('#include "foundation/PxVec3.h"\n#include "foundation/PxMath.h"\n#include "foundation/PxIntrinsics.h"\nnamespace physx { namespace Dy {\n'+original+'\n}}\n'+r'''
extern "C" void velocity(unsigned count,const float* input,const float* gravity,const float* settings,float* output){
 for(unsigned i=0;i<count;++i){const float* v=input+6*i;const float* g=gravity+3*i;const float* s=settings+7*i;
  physx::PxVec3 linear(v[0],v[1],v[2]),angular(v[3],v[4],v[5]);
  physx::Dy::bodyCoreComputeUnconstrainedVelocity(physx::PxVec3(g[0],g[1],g[2]),s[0],s[1],s[2],s[3],s[4],s[5],linear,angular,s[6]!=0);
  float* out=output+6*i;out[0]=linear.x;out[1]=linear.y;out[2]=linear.z;out[3]=angular.x;out[4]=angular.y;out[5]=angular.z;
 }
}
''')
    library=directory/'rigid-velocity.so'
    command=['c++','-std=c++17','-shared','-fPIC','-O2','-DNDEBUG','-ffp-contract=off','-I'+str(sdk/'include'),str(file),'-o',str(library)]
    result=subprocess.run(command,capture_output=True,text=True);(directory/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Pinned rigid helper failed to compile: '+result.stderr)
    lib=ctypes.CDLL(str(library));lib.velocity.argtypes=[ctypes.c_uint]+[ctypes.c_void_p]*4;lib.velocity.restype=None
    return lib,dict(source_sha256=digest(source),bridge_sha256=digest(file),library_sha256=digest(library),command=command,
        foundation_headers_sha256={str(p):digest(p) for p in (sdk/'include/foundation').glob('*.h')})


def velocity(lib,values,gravity,settings):
    values=np.ascontiguousarray(values,np.float32);gravity=np.ascontiguousarray(gravity,np.float32);settings=np.ascontiguousarray(settings,np.float32)
    if values.shape!=(len(values),2,3) or gravity.shape!=(len(values),3) or settings.shape!=(len(values),7):raise ValueError('Invalid rigid source inputs')
    result=np.empty_like(values);lib.velocity(len(values),values.ctypes.data,gravity.ctypes.data,settings.ctypes.data,result.ctypes.data)
    return result
