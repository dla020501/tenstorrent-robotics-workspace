#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "scalar_fp32.hpp"

__attribute__((optimize("no-fast-math","fp-contract=off")))
void kernel_main() {
    constexpr uint32_t k=get_compile_time_arg_val(0),n=get_compile_time_arg_val(1),cores=get_compile_time_arg_val(2);
    constexpr auto ax=TensorAccessorArgs<3>();
    constexpr auto aw=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ab=TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    constexpr auto ay=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    TensorAccessor input(ax,get_common_arg_val<uint32_t>(0),k*4);
    TensorAccessor weight(aw,get_common_arg_val<uint32_t>(1),k*4);
    TensorAccessor bias(ab,get_common_arg_val<uint32_t>(2),n*4);
    TensorAccessor output(ay,get_common_arg_val<uint32_t>(3),n*4);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),wptr=iptr+3*k*4,bptr=wptr+k*4,optr=bptr+64;
    Noc noc(0);
    for (uint32_t row=0;row<3;++row)
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr+row*k*4),k*4,{.page_id=row},{});
    noc.async_read_barrier();
    auto x=reinterpret_cast<volatile float*>(iptr),w=reinterpret_cast<volatile float*>(wptr);
    auto b=reinterpret_cast<volatile float*>(bptr),y=reinterpret_cast<volatile float*>(optr);
    for (uint32_t block=get_arg_val<uint32_t>(0);block<n/16;block+=cores) {
        noc.async_read(bias,CoreLocalMem<uint32_t>(bptr),64,{.page_id=0,.offset_bytes=block*64},{});
        noc.async_read_barrier();
        for (uint32_t out=0;out<16;++out) {
            noc.async_read(weight,CoreLocalMem<uint32_t>(wptr),k*4,{.page_id=block*16+out},{});
            noc.async_read_barrier();
            for (uint32_t row=0;row<3;++row) {
                volatile float sum=0.0f;
                if constexpr (k==32) sum=rvq_dot_32(x+row*k,w);
                else for (uint32_t i=0;i<k;++i) {
                    volatile float product=x[row*k+i]*w[i];sum=sum+product;
                }
                y[row*16+out]=sum+b[out];
            }
        }
        for (uint32_t row=0;row<3;++row)
            noc.async_write(CoreLocalMem<uint32_t>(optr+row*64),output,64,{}, {.page_id=row,.offset_bytes=block*64});
        noc.async_write_barrier();
    }
}
