#pragma once
#include "api/compile_time_args.h"

struct AttentionPhase {
    uint32_t op,a,b,out,m,n,k,ta,tb,heads,ga,gb,cast;
};

template<uint32_t I>
constexpr AttentionPhase attention_phase() {
    return {get_ct_arg<3+13*I>(),get_ct_arg<4+13*I>(),get_ct_arg<5+13*I>(),
            get_ct_arg<6+13*I>(),get_ct_arg<7+13*I>(),get_ct_arg<8+13*I>(),
            get_ct_arg<9+13*I>(),get_ct_arg<10+13*I>(),get_ct_arg<11+13*I>(),
            get_ct_arg<12+13*I>(),get_ct_arg<13+13*I>(),get_ct_arg<14+13*I>(),get_ct_arg<15+13*I>()};
}

template<uint32_t Tensor>
constexpr bool attention_bf16() {
    return get_ct_arg<3+13*get_ct_arg<1>()+Tensor>()!=0;
}
