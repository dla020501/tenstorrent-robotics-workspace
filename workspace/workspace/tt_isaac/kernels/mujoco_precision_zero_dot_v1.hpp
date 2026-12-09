// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
#include <math.h>
namespace mujoco_precision_implicit {
using mjtNum=double;
inline double mju_sqrt(double x){return sqrt(x);}
inline void mju_copy(double* a,const double* b,int n){for(int i=0;i<n;i++)a[i]=b[i];}
inline mjtNum mju_dot(const mjtNum* vec1, const mjtNum* vec2, int n) {
  mjtNum res = 0;
  int i = 0;
  int n_4 = n - 4;
#ifdef mjUSEAVX

  // vector part
  if (n_4 >= 0) {
    __m256d sum, prod, val1, val2;
    __m128d vlow, vhigh, high64;

    // init
    val1 = _mm256_loadu_pd(vec1);
    val2 = _mm256_loadu_pd(vec2);
    sum = _mm256_mul_pd(val1, val2);
    i = 4;

    // parallel computation
    while (i <= n_4) {
      val1 = _mm256_loadu_pd(vec1+i);
      val2 = _mm256_loadu_pd(vec2+i);
      prod = _mm256_mul_pd(val1, val2);
      sum = _mm256_add_pd(sum, prod);
      i += 4;
    }

    // reduce
    vlow = _mm256_castpd256_pd128(sum);
    vhigh = _mm256_extractf128_pd(sum, 1);
    vlow = _mm_add_pd(vlow, vhigh);
    high64 = _mm_unpackhi_pd(vlow, vlow);
    res = _mm_cvtsd_f64(_mm_add_sd(vlow, high64));
  }

#else
  // do the same order of additions as the AVX intrinsics implementation.
  // this is faster than the simple for loop you'd expect for a dot product,
  // and produces exactly the same results.
  mjtNum res0 = 0;
  mjtNum res1 = 0;
  mjtNum res2 = 0;
  mjtNum res3 = 0;

  for (; i <= n_4; i+=4) {
    if(!((vec1[i]==0. && isfinite(vec2[i]))||(vec2[i]==0. && isfinite(vec1[i]))))res0 += vec1[i] * vec2[i];
    if(!((vec1[i+1]==0. && isfinite(vec2[i+1]))||(vec2[i+1]==0. && isfinite(vec1[i+1]))))res1 += vec1[i+1] * vec2[i+1];
    if(!((vec1[i+2]==0. && isfinite(vec2[i+2]))||(vec2[i+2]==0. && isfinite(vec1[i+2]))))res2 += vec1[i+2] * vec2[i+2];
    if(!((vec1[i+3]==0. && isfinite(vec2[i+3]))||(vec2[i+3]==0. && isfinite(vec1[i+3]))))res3 += vec1[i+3] * vec2[i+3];
  }
  res = (res0 + res2) + (res1 + res3);
#endif

  // process remaining
  int n_i = n - i;
  if (n_i == 3) {
    res += vec1[i]*vec2[i] + vec1[i+1]*vec2[i+1] + vec1[i+2]*vec2[i+2];
  } else if (n_i == 2) {
    res += vec1[i]*vec2[i] + vec1[i+1]*vec2[i+1];
  } else if (n_i == 1) {
    res += vec1[i]*vec2[i];
  }
  return res;
}
inline int mju_cholFactor(mjtNum* mat, int n, mjtNum mindiag) {
  int rank = n;
  mjtNum tmp;

  // in-place Cholesky factorization
  for (int j=0; j < n; j++) {
    // compute new diagonal
    tmp = mat[j*(n+1)];
    if (j) {
      tmp -= mju_dot(mat+j*n, mat+j*n, j);
    }

    // correct diagonal values below threshold
    if (tmp < mindiag) {
      tmp = mindiag;
      rank--;
    }

    // save diagonal
    mat[j*(n+1)] = mju_sqrt(tmp);

    // process off-diagonal entries
    tmp = 1/mat[j*(n+1)];
    for (int i=j+1; i < n; i++) {
      mat[i*n+j] = (mat[i*n+j] - mju_dot(mat+i*n, mat+j*n, j)) * tmp;
    }
  }

  return rank;
}
inline void mju_cholSolve(mjtNum* res, const mjtNum* mat, const mjtNum* vec, int n) {
  // copy if source and destination are different
  if (res != vec) {
    mju_copy(res, vec, n);
  }

  // forward substitution: solve L*res = vec
  for (int i=0; i < n; i++) {
    if (i) {
      res[i] -= mju_dot(mat+i*n, res, i);
    }

    // diagonal
    res[i] /= mat[i*(n+1)];
  }

  // backward substitution: solve L'*res = res
  for (int i=n-1; i >= 0; i--) {
    if (i < n-1) {
      for (int j=i+1; j < n; j++) {
        res[i] -= mat[j*n+i] * res[j];
      }
    }
    // diagonal
    res[i] /= mat[i*(n+1)];
  }
}

// Real metadata: original affine actuator bias velocity coefficients (36),
// followed by original generalized damping (54). Fixed gain has zero derivative.
// The input row stride permits aligned device pages without changing the model.
inline int solve(const float* mass,const float* moment,const float* smooth,
                 const float* constraint,const double* metadata,int stride,
                 double* matrix,double* acceleration) {
  for(int i=0;i<54;i++) {
    acceleration[i]=double(smooth[i])+double(constraint[i]);
    for(int j=0;j<54;j++) {
      double derivative=0;
      for(int k=0;k<36;k++) {
        if(moment[k*stride+i]!=0.f && moment[k*stride+j]!=0.f && metadata[k]!=0.)
          derivative+=double(moment[k*stride+i])*double(moment[k*stride+j])*metadata[k];
      }
      if(i==j)derivative-=metadata[36+i];
      matrix[i*54+j]=double(mass[i*stride+j])-0.005*derivative;
    }
  }
  int rank=mju_cholFactor(matrix,54,1e-15);
  if(rank==54)mju_cholSolve(acceleration,matrix,acceleration,54);
  else for(int i=0;i<54;i++)acceleration[i]=NAN;
  return rank;
}
}
