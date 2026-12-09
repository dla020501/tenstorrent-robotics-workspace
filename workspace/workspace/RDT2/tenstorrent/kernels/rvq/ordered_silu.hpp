#pragma once
#include <stdint.h>

// Scalar adaptation of SLEEF xexpf, revision
// 5a1d179df9cf652951b59010a2d2075372d67f68 (the installed PyTorch pin).
// Copyright Naoki Shibata and contributors 2010 - 2024.
// Distributed under the Boost Software License 1.0; see LICENSE.sleef.txt.
__attribute__((optimize("no-fast-math","fp-contract=off")))
inline float rvq_exp_sleef(float value) {
    if (value!=value) return value;
    if (value<-104.0f) return 0.0f;
    if (value>100.0f) {union {uint32_t bits;float value;} inf{0x7f800000U};return inf.value;}
    const float scaled=value*1.442695040888963407359924681001892137426645954152985934135449406931f;
    int q=int(scaled);const float fraction=scaled-float(q);
    if (fraction>0.5f || (fraction==0.5f && (q&1))) ++q;
    if (fraction<-0.5f || (fraction==-0.5f && (q&1))) --q;
    float s=__builtin_fmaf(float(q),-0.693145751953125f,value);
    s=__builtin_fmaf(float(q),-1.428606765330187045e-06f,s);
    float polynomial=0.000198527617612853646278381f;
    polynomial=__builtin_fmaf(polynomial,s,0.00139304355252534151077271f);
    polynomial=__builtin_fmaf(polynomial,s,0.00833336077630519866943359f);
    polynomial=__builtin_fmaf(polynomial,s,0.0416664853692054748535156f);
    polynomial=__builtin_fmaf(polynomial,s,0.166666671633720397949219f);
    polynomial=__builtin_fmaf(polynomial,s,0.5f);
    const float squared=s*s;
    const float remainder=__builtin_fmaf(squared,polynomial,s);
    float result=1.0f+remainder;
    const int half=q>>1;
    union {uint32_t bits;float value;} first{uint32_t(half+127)<<23},second{uint32_t(q-half+127)<<23};
    result=result*first.value;
    return result*second.value;
}

__attribute__((optimize("no-fast-math","fp-contract=off")))
inline float rvq_silu(float value) {
    const float denominator=1.0f+rvq_exp_sleef(-value);
    return value/denominator;
}
