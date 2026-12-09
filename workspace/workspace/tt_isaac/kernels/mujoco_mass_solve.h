#pragma once
#include <math.h>
namespace mujoco_mass_solve {
// qLD is the upper Cholesky factor: M = U^T U. Lower entries are unused.
inline bool solve(const float* upper, unsigned stride, const float* rhs, double* out) {
  for(unsigned i=0;i<54;++i){
    if(!isfinite(rhs[i]) || !isfinite(upper[i*stride+i]) || upper[i*stride+i]<=0)return false;
    for(unsigned j=i;j<54;++j)if(!isfinite(upper[i*stride+j]))return false;
  }
  for(unsigned i=0;i<54;++i){
    double value=rhs[i];
    for(unsigned j=0;j<i;++j)value-=double(upper[j*stride+i])*out[j];
    out[i]=value/double(upper[i*stride+i]);
  }
  for(int i=53;i>=0;--i){
    double value=out[i];
    for(unsigned j=i+1;j<54;++j)value-=double(upper[i*stride+j])*out[j];
    out[i]=value/double(upper[i*stride+i]);
    if(!isfinite(out[i]))return false;
  }
  return true;
}
}
