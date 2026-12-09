// Scalar support for the unmodified MuJoCo 3.3.2 box-box equations.
// Host verification and device builds share this implementation. No host API.
#pragma once
#include <math.h>

namespace mujoco_cbox {
#ifdef TT_CBOX_FP32
using mjtNum = float;
inline mjtNum cbox_sqrt(mjtNum x) { return sqrtf(x); }
inline mjtNum mju_abs(mjtNum x) { return fabsf(x); }
#else
using mjtNum = double;
inline mjtNum cbox_sqrt(mjtNum x) { return sqrt(x); }
inline mjtNum mju_abs(mjtNum x) { return fabs(x); }
#endif
constexpr mjtNum mjMINVAL = 1E-15;
constexpr int mjMAXCONPAIR = 50;
struct mjModel { mjtNum geom_size[6]; };
struct mjData { mjtNum geom_xpos[6],geom_xmat[18]; };
struct mjContact { mjtNum dist,pos[3],frame[9]; int dim; };
inline void mju_zero(mjtNum* a,int n) { for(int i=0;i<n;i++)a[i]=0; }
inline void mju_zero3(mjtNum* a) { mju_zero(a,3); }
inline void mju_copy(mjtNum* a,const mjtNum* b,int n) { for(int i=0;i<n;i++)a[i]=b[i]; }
inline void mju_copy3(mjtNum* a,const mjtNum* b) { mju_copy(a,b,3); }
inline void mju_add3(mjtNum* a,const mjtNum* b,const mjtNum* c) { for(int i=0;i<3;i++)a[i]=b[i]+c[i]; }
inline void mju_sub3(mjtNum* a,const mjtNum* b,const mjtNum* c) { for(int i=0;i<3;i++)a[i]=b[i]-c[i]; }
inline void mju_scl3(mjtNum* a,const mjtNum* b,mjtNum c) { for(int i=0;i<3;i++)a[i]=b[i]*c; }
inline void mju_addToScl3(mjtNum* a,const mjtNum* b,mjtNum c) { for(int i=0;i<3;i++)a[i]+=b[i]*c; }
inline mjtNum mju_dot3(const mjtNum* a,const mjtNum* b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline mjtNum mju_normalize3(mjtNum* a) {
    mjtNum n=cbox_sqrt(mju_dot3(a,a));
    if(n<mjMINVAL){a[0]=1;a[1]=a[2]=0;}
    else {mjtNum inverse=1/n;for(int i=0;i<3;i++)a[i]*=inverse;}
    return n;
}
inline void mju_mulMatTVec3(mjtNum* a,const mjtNum* b,const mjtNum* c) {
    mjtNum t[3];for(int i=0;i<3;i++)t[i]=b[i]*c[0]+b[3+i]*c[1]+b[6+i]*c[2];mju_copy3(a,t);
}
inline void mju_mulMatVec3(mjtNum* a,const mjtNum* b,const mjtNum* c) {
    mjtNum t[3];for(int i=0;i<3;i++)t[i]=mju_dot3(b+i*3,c);mju_copy3(a,t);
}
inline void mju_mulMatTMat3(mjtNum* a,const mjtNum* b,const mjtNum* c) {
    mjtNum t[9];for(int i=0;i<3;i++)for(int j=0;j<3;j++)t[i*3+j]=b[i]*c[j]+b[3+i]*c[3+j]+b[6+i]*c[6+j];mju_copy(a,t,9);
}
inline void mju_mulMatMatT3(mjtNum* a,const mjtNum* b,const mjtNum* c) {
    mjtNum t[9];for(int i=0;i<3;i++)for(int j=0;j<3;j++)t[i*3+j]=mju_dot3(b+i*3,c+j*3);mju_copy(a,t,9);
}
inline void mju_transpose(mjtNum* a,const mjtNum* b,int rows,int cols) {
    for(int i=0;i<rows;i++)for(int j=0;j<cols;j++)a[j*rows+i]=b[i*cols+j];
}
inline int outside(const mjtNum* point,const mjtNum* pos,const mjtNum* mat,const mjtNum* size,mjtNum inflate) {
    mjtNum v[3];mju_sub3(v,point,pos);mju_mulMatTVec3(v,mat,v);
    for(int i=0;i<3;i++)if(v[i]>size[i]*inflate || v[i]<-size[i]*inflate)return 1;
    bool inside=true;for(int i=0;i<3;i++)inside=inside && v[i]<size[i]/inflate && v[i]>-size[i]/inflate;
    return inside?-1:0;
}
inline void make_frame(mjtNum* f) {
    mju_normalize3(f);
    if(mju_dot3(f+3,f+3)<.25){mju_zero3(f+3);if(f[1]<.5 && f[1]>-.5)f[4]=1;else f[5]=1;}
    mjtNum t[3];mju_scl3(t,f,mju_dot3(f,f+3));mju_sub3(f+3,f+3,t);mju_normalize3(f+3);
    f[6]=f[1]*f[5]-f[2]*f[4];f[7]=f[2]*f[3]-f[0]*f[5];f[8]=f[0]*f[4]-f[1]*f[3];
}
} // namespace mujoco_cbox
