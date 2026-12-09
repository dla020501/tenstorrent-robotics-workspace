#pragma once
#include <stdint.h>

// Fixed-shape scalar transcription of the eight-lane Welford/cascade order
// in the installed PyTorch moments_utils.h. Explicit FMA and separate
// operations preserve the qualified CPU rounding sequence on dataflow RISC-V.
struct RVQMoments8 {
    uint32_t count=0;
    float mean[8]={};
    float m2[8]={};
};

__attribute__((optimize("no-fast-math","fp-contract=off")))
inline void rvq_merge_moments8(const RVQMoments8& incoming,RVQMoments8& state) {
    const uint32_t count=state.count+incoming.count;
    const float fraction=count?float(incoming.count)/float(count):0.0f;
    for (uint32_t lane=0;lane<8;++lane) {
        const float delta=incoming.mean[lane]-state.mean[lane];
        const float sum=state.m2[lane]+incoming.m2[lane];
        const float correction=fraction*delta;
        const float old_delta=delta*float(state.count);
        state.mean[lane]=state.mean[lane]+correction;
        state.m2[lane]=__builtin_fmaf(old_delta,correction,sum);
    }
    state.count=count;
}

__attribute__((optimize("no-fast-math","fp-contract=off")))
inline void rvq_moments8(const volatile float* values,uint32_t channels,uint32_t time,float& mean,float& variance) {
    const uint32_t size=channels*time,blocks=size/128;
    uint32_t depth=0;
    for (uint32_t limit=1;limit<blocks;limit<<=1) ++depth;
    RVQMoments8 stack[8];
    for (uint32_t block=0;block<blocks;++block) {
        RVQMoments8 current;current.count=16;
        for (uint32_t j=0;j<16;++j) {
            const float fraction=1.0f/float(j+1);
            for (uint32_t lane=0;lane<8;++lane) {
                const uint32_t index=block*128+j*8+lane;
                const float x=values[(index%time)*channels+index/time];
                const float delta=x-current.mean[lane];
                current.mean[lane]=__builtin_fmaf(fraction,delta,current.mean[lane]);
                const float next_delta=x-current.mean[lane];
                current.m2[lane]=__builtin_fmaf(delta,next_delta,current.m2[lane]);
            }
        }
        rvq_merge_moments8(current,stack[0]);
        uint32_t mask=block+1;
        for (uint32_t level=1;level<depth && (mask&1)==0;++level) {
            rvq_merge_moments8(stack[level-1],stack[level]);
            stack[level-1]=RVQMoments8{};mask>>=1;
        }
    }
    for (uint32_t level=1;level<depth;++level) rvq_merge_moments8(stack[level],stack[0]);
    uint32_t count=0;mean=0.0f;float m2=0.0f;
    const uint32_t per_lane=size/8;
    for (uint32_t lane=0;lane<8;++lane) {
        const uint32_t next=count+per_lane;
        const float fraction=float(per_lane)/float(next);
        const float delta=stack[0].mean[lane]-mean;
        mean=__builtin_fmaf(fraction,delta,mean);
        const float squared=delta*delta;
        const float weighted=squared*fraction;
        const float addition=__builtin_fmaf(weighted,float(count),stack[0].m2[lane]);
        m2=m2+addition;count=next;
    }
    variance=m2/float(size);
}
