#pragma once
// Complete original pair list, FP64 bounds and FP32 public geometry.
// The same scalar routine can be compiled for host validation and device RISC.
namespace mujoco_broadphase {
inline double absolute(double x) { return x < 0.0 ? -x : x; }
inline bool finite(double x) { return x == x && x <= 1.7976931348623157e308 && x >= -1.7976931348623157e308; }
inline bool evaluate(const float* position, const float* rotation,
                     const double* bounds, const unsigned* plane,
                     const unsigned* pairs, const unsigned* pair_groups,
                     unsigned ngeom, unsigned npair, unsigned ngroup,
                     double margin, double* center, double* extent,
                     unsigned* possible, unsigned* active) {
  for (unsigned g=0; g<ngroup; ++g) active[g]=0;
  if (!finite(margin) || margin < 0) return false;
  for (unsigned g=0; g<ngeom; ++g) {
    for (unsigned axis=0; axis<3; ++axis) {
      const unsigned row=9*g+3*axis;
      double c=0, e=0;
      for (unsigned k=0; k<3; ++k) {
        double r=rotation[row+k], b=bounds[6*g+k], h=bounds[6*g+3+k];
        if (!finite(r) || !finite(b) || !finite(h) || h<0) return false;
        c += r*b; e += absolute(r)*h;
      }
      double p=position[3*g+axis];
      if (!finite(p)) return false;
      center[3*g+axis]=p+c; extent[3*g+axis]=e;
    }
  }
  for (unsigned i=0; i<npair; ++i) {
    const unsigned a=pairs[2*i], b=pairs[2*i+1], group=pair_groups[i];
    if (a>=ngeom || b>=ngeom || group>=ngroup) return false;
    bool hit=true;
    if (plane[a]) {
      double distance=0, radius=0;
      for (unsigned k=0; k<3; ++k) {
        double normal=rotation[9*a+3*k+2];
        distance += (center[3*b+k]-position[3*a+k])*normal;
        radius += extent[3*b+k]*absolute(normal);
      }
      hit=distance-radius<=margin;
    } else {
      for (unsigned k=0; k<3; ++k)
        hit=hit && absolute(center[3*a+k]-center[3*b+k])-extent[3*a+k]-extent[3*b+k]<=margin;
    }
    possible[i]=hit; active[group]|=hit;
  }
  return true;
}
}
