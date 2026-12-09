#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ordered_moments.hpp"

__attribute__((optimize("no-fast-math","fp-contract=off")))
void kernel_main() {
    constexpr uint32_t channels=get_compile_time_arg_val(0),time=get_compile_time_arg_val(1),size=channels*time;
    constexpr auto ax=TensorAccessorArgs<2>();
    constexpr auto ag=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ab=TensorAccessorArgs<decltype(ag)::next_compile_time_args_offset()>();
    constexpr auto ay=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    constexpr auto as=TensorAccessorArgs<decltype(ay)::next_compile_time_args_offset()>();
    TensorAccessor input(ax,get_common_arg_val<uint32_t>(0),channels*4);
    TensorAccessor gamma(ag,get_common_arg_val<uint32_t>(1),channels*4);
    TensorAccessor beta(ab,get_common_arg_val<uint32_t>(2),channels*4);
    TensorAccessor output(ay,get_common_arg_val<uint32_t>(3),channels*4);
    TensorAccessor statistics(as,get_common_arg_val<uint32_t>(4),32);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),gptr=iptr+size*4,bptr=gptr+channels*4;
    const uint32_t optr=bptr+channels*4,sptr=optr+size*4;
    Noc noc(0);
    for (uint32_t row=0;row<time;++row)
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr+row*channels*4),channels*4,{.page_id=row},{});
    noc.async_read(gamma,CoreLocalMem<uint32_t>(gptr),channels*4,{.page_id=0},{});
    noc.async_read(beta,CoreLocalMem<uint32_t>(bptr),channels*4,{.page_id=0},{});
    noc.async_read_barrier();
    auto x=reinterpret_cast<volatile float*>(iptr);
    auto g=reinterpret_cast<volatile float*>(gptr);
    auto b=reinterpret_cast<volatile float*>(bptr);
    auto y=reinterpret_cast<volatile float*>(optr);
    auto stats=reinterpret_cast<volatile float*>(sptr);
    float mean,variance;rvq_moments8(x,channels,time,mean,variance);
    const float inverse=float(1.0/__builtin_sqrt(double(variance<0?0.0f:variance)+1.0e-6));
    for (uint32_t c=0;c<channels;++c) {
        const float scale=inverse*g[c];
        const float offset=__builtin_fmaf(-scale,mean,b[c]);
        for (uint32_t row=0;row<time;++row) y[row*channels+c]=__builtin_fmaf(scale,x[row*channels+c],offset);
    }
    stats[0]=mean;stats[1]=variance;stats[2]=inverse;
    for (uint32_t i=3;i<8;++i) stats[i]=0.0f;
    for (uint32_t row=0;row<time;++row)
        noc.async_write(CoreLocalMem<uint32_t>(optr+row*channels*4),output,channels*4,{}, {.page_id=row});
    noc.async_write(CoreLocalMem<uint32_t>(sptr),statistics,32,{}, {.page_id=0});
    noc.async_write_barrier();
}
