#pragma once
#include "api/compile_time_args.h"

struct FfnPhase {
    uint32_t op,a,b,seed,out,second,m,n,k,ta,tb;
};

template<uint32_t I>
constexpr FfnPhase ffn_phase() {
    return {get_ct_arg<3+11*I>(),get_ct_arg<4+11*I>(),get_ct_arg<5+11*I>(),
            get_ct_arg<6+11*I>(),get_ct_arg<7+11*I>(),get_ct_arg<8+11*I>(),
            get_ct_arg<9+11*I>(),get_ct_arg<10+11*I>(),get_ct_arg<11+11*I>(),
            get_ct_arg<12+11*I>(),get_ct_arg<13+11*I>()};
}
