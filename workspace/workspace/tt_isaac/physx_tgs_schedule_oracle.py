"""Execute unchanged pinned TGS scheduling with recording-only body facades.

This validates call order and parameters, not the mocked bodies' physics.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .storage import ROOT
from .decplm_parameter_world import digest
from .physx_patch_oracle import function


def build(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sdk = ROOT/'third_party/PhysX-5.4.2/physx'
    source = sdk/'source/lowleveldynamics/src/DyTGSDynamics.cpp'
    original = function(source.read_text(), 'void DynamicsTGSContext::iterativeSolveIsland(')
    facade = r'''
#include <vector>
#include "foundation/PxMath.h"
#define PX_PROFILE_ZONE(a,b)
using namespace physx;
struct Event {float kind,actor,dt,elapsed,minPen;};
static std::vector<Event> events;
static void emit(int kind,int actor=0,float dt=0,float elapsed=0,float minPen=0){
 events.push_back({float(kind),float(actor),dt,elapsed,minPen});
}
struct Accumulator {void reset(){}};
struct Errors {Accumulator mPositionIterationErrorAccumulator,mVelocityIterationErrorAccumulator;};
struct Stats {Errors contactErrorAccumulator;};
struct SolverContext {Accumulator* contactErrorAccumulator=nullptr;bool isPositionIteration=true;};
struct Articulation {
 int id;
 void solveInternalConstraints(float dt,float,bool velocity,bool,float elapsed,float,bool){emit(velocity?2:1,id,dt,elapsed);}
 void concludeInternalConstraints(bool){emit(3,id);}
 void writebackInternalConstraints(bool){emit(4,id);}
};
namespace Dy {struct ArticulationSolverDesc {Articulation* articulation;unsigned linkCount=26;};}
using Dy::ArticulationSolverDesc;
struct PxsIslandIndices {unsigned articulations=2,bodies=1;};
struct SolverIslandObjectsStep {
 unsigned solverBodyOffset=0;int *orderedConstraintDescs=nullptr,*constraintBatchHeaders=nullptr;
 int* bodies=nullptr;int* nodeIndexArray=nullptr;int* externalAccelerations=nullptr;
};
struct Pool {int values[54]{};int* begin(){return values;}unsigned size()const{return 54;}};
struct ThreadContext {
 unsigned numContactConstraintBatches=1;
 Pool mZVector,mDeltaV;
 Articulation actors[2]{{0},{1}};
 ArticulationSolverDesc descriptors[2]{{&actors[0]},{&actors[1]}};
 Stats stats;
 ArticulationSolverDesc* getArticulations(){return descriptors;}
 Stats& getSimStats(){return stats;}
};
struct FeatherstoneArticulation {template<class... T> static void applyTgsSubstepForces(T...){emit(5);}};
struct ArticulationPImpl {
 template<class... T> static void updateDeltaMotion(ArticulationSolverDesc& d,float dt,T...){emit(6,d.articulation->id,dt);}
 static void saveVelocityTGS(Articulation* a,float){emit(7,a->id);}
};
struct DynamicsTGSContext {
 bool mIsExternalForcesEveryTgsIterationEnabled=false,mIsResidualReportingEnabled=false;
 int mContextID=0;
 float mInvDt=200.f,mDt=.005f;
 Pool mSolverBodyVelPool,mSolverBodyTxInertiaPool,mSolverBodyDataPool2;
 template<class... T> void integrateBodiesAndApplyGravity(T...){emit(8);}
 template<class... T> void applySubstepGravity(T...){emit(9);}
 template<class... T> void applyArticulationTgsSubstepForces(T...){emit(10);}
 void integrateBodies(const SolverIslandObjectsStep&,unsigned,int*,int*,int*,float dt,float,bool,float){emit(11,0,dt);}
 void solveConstraintsIteration(int*,int*,unsigned,float,int*,float elapsed,float minPen,SolverContext& c){emit(c.isPositionIteration?12:13,0,0,elapsed,minPen);}
 template<bool parallel> void solveConcludeConstraintsIteration(int*,int*,unsigned,int*,float elapsed,SolverContext&,int){emit(14,0,0,elapsed);}
 void stepArticulations(ThreadContext& t,const PxsIslandIndices& c,float dt,float){
  for(unsigned i=0;i<c.articulations;++i)emit(6,i,dt);
 }
 template<class... T> void writebackConstraintsIteration(T...){emit(15);}
 void iterativeSolveIsland(const SolverIslandObjectsStep&,const PxsIslandIndices&,ThreadContext&,PxReal,PxReal,PxU32,PxU32,SolverContext&,PxReal,PxReal);
};
'''
    suffix = r'''
extern "C" unsigned record(unsigned position,unsigned velocity,unsigned contacts,float dt,float* output){
 events.clear();DynamicsTGSContext context;context.mDt=dt;context.mInvDt=1.f/dt;
 ThreadContext thread;thread.numContactConstraintBatches=contacts;
 SolverIslandObjectsStep objects;PxsIslandIndices counts;SolverContext cache;
 context.iterativeSolveIsland(objects,counts,thread,dt/position,position/dt,position,velocity,cache,1.f,2.f/PxSqrt(float(position)));
 for(unsigned i=0;i<events.size();++i){const auto& e=events[i];float* o=output+5*i;
  o[0]=e.kind;o[1]=e.actor;o[2]=e.dt;o[3]=e.elapsed;o[4]=e.minPen;}
 return unsigned(events.size());
}
'''
    cpp = directory/'schedule-oracle.cpp'
    cpp.write_text(facade + '\n' + original + '\n' + suffix)
    shared = directory/'schedule-oracle.so'
    command = ['c++','-std=c++17','-shared','-fPIC','-O2','-DNDEBUG',
               '-I'+str(sdk/'include'),str(cpp),'-o',str(shared)]
    result = subprocess.run(command, capture_output=True, text=True)
    (directory/'compile.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Pinned schedule facade failed to compile: '+result.stderr)
    lib = ctypes.CDLL(str(shared))
    lib.record.argtypes = [ctypes.c_uint]*3 + [ctypes.c_float,ctypes.c_void_p]
    lib.record.restype = ctypes.c_uint
    return lib, dict(source_sha256=digest(source),bridge_sha256=digest(cpp),
                     library_sha256=digest(shared),command=command,
                     scope='Unchanged iterativeSolveIsland body; body/constraint operations record calls only')


def record(lib, position, velocity, contacts, dt=.005):
    if not (1 <= position <= 255 and 0 <= velocity <= 255 and contacts in (0,1)):
        raise ValueError('Invalid original-scene iteration request')
    output = np.empty((8192,5),np.float32)
    count = lib.record(position,velocity,contacts,dt,output.ctypes.data)
    if count > len(output):
        raise RuntimeError('Unexpected source schedule size')
    return output[:count].copy()
