// Scalar types for the unmodified MuJoCo3.3.2 GJK/EPA equations.
// Model metadata is a local two-object view of the original geometry buffers.
#pragma once
#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include "mujoco_cbox_support.hpp"

namespace native_ccd {
using mjtNum=double;
constexpr double mjMINVAL=1e-15,mjMAXVAL=1e10,mjMAX_LIMIT=DBL_MAX;
constexpr int mjMAXCONPAIR=50,mjMAX_EPA_ITERATIONS=170,mjMAX_POLYVERT=150;
constexpr double mjFACE_TOL=.99999872,mjEDGE_TOL=.00159999931;
constexpr int mjGEOM_HFIELD=1,mjGEOM_SPHERE=2,mjGEOM_CAPSULE=3,mjGEOM_BOX=6,mjGEOM_MESH=7;
using mujoco_cbox::mju_mulMatVec3;
using mujoco_cbox::mju_normalize3;
inline double mju_sqrt(double x){return sqrt(x);}
inline double mju_abs(double x){return fabs(x);}
struct mjModel {
    int* geom_dataid;double* geom_size;
    float* mesh_vert;int* mesh_vertadr;int* mesh_vertnum;int* mesh_graphadr;int* mesh_graph;
    int *mesh_polyadr,*mesh_polymap,*mesh_polymapadr,*mesh_polymapnum;
    int *mesh_polyvert,*mesh_polyvertadr,*mesh_polyvertnum;double* mesh_polynormal;
};
struct mjData {double* geom_xpos;double* geom_xmat;};
struct _mjCCDObj {
    const mjModel* model;const mjData* data;
    int geom,geom_type,vertindex,meshindex,flex,elem,vert;
    double margin,rotate[4];
    void (*center)(double*,const _mjCCDObj*);
    void (*support)(double*,_mjCCDObj*,const double*);
    double prism[6][3];
    uint32_t* warnings;  // Explicit device diagnostics instead of host logging.
};
using mjCCDObj=_mjCCDObj;
void mjc_pointSupport(double*,mjCCDObj*,const double*);
void mjc_lineSupport(double*,mjCCDObj*,const double*);
}
