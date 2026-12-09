#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

// Original CPU three-row convolution: bias first, then channel/kernel
// products with separate FP32 multiply and add roundings.
__attribute__((optimize("no-fast-math")))
void kernel_main() {
    constexpr uint32_t channels=get_compile_time_arg_val(0),outputs=get_compile_time_arg_val(1);
    constexpr uint32_t time=get_compile_time_arg_val(2),stride=get_compile_time_arg_val(3);
    constexpr uint32_t left=get_compile_time_arg_val(4),cores=get_compile_time_arg_val(5);
    constexpr auto ai=TensorAccessorArgs<6>();
    constexpr auto aw=TensorAccessorArgs<decltype(ai)::next_compile_time_args_offset()>();
    constexpr auto ab=TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    TensorAccessor input(ai,get_common_arg_val<uint32_t>(0),channels*4);
    TensorAccessor weight(aw,get_common_arg_val<uint32_t>(1),channels*3*4);
    TensorAccessor bias(ab,get_common_arg_val<uint32_t>(2),outputs*4);
    TensorAccessor output(ao,get_common_arg_val<uint32_t>(3),outputs*4);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),wptr=iptr+time*channels*4;
    const uint32_t bptr=wptr+channels*3*4,optr=bptr+16*4;
    Noc noc(0);
    for (uint32_t row=0;row<time;++row)
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr+row*channels*4),channels*4,{.page_id=row},{});
    noc.async_read_barrier();
    auto values=reinterpret_cast<volatile float*>(iptr);
    auto weights=reinterpret_cast<volatile float*>(wptr);
    auto biases=reinterpret_cast<volatile float*>(bptr);
    auto result=reinterpret_cast<volatile float*>(optr);
    for (uint32_t block=get_arg_val<uint32_t>(0);block<outputs/16;block+=cores) {
        noc.async_read(bias,CoreLocalMem<uint32_t>(bptr),64,{.page_id=0,.offset_bytes=block*64},{});
        noc.async_read_barrier();
        for (uint32_t out=0;out<16;++out) {
            for (uint32_t offset=0;offset<channels*3*4;offset+=channels*4)
                noc.async_read(weight,CoreLocalMem<uint32_t>(wptr+offset),channels*4,
                    {.page_id=block*16+out,.offset_bytes=offset},{});
            noc.async_read_barrier();
            volatile float sums[3]={biases[out],biases[out],biases[out]};
            for (uint32_t channel=0;channel<channels;++channel) {
                for (uint32_t kernel=0;kernel<3;++kernel) {
                    const float w=weights[channel*3+kernel];
                    for (uint32_t row=0;row<3;++row) {
                        const int source=int(row*stride+kernel)-int(left);
                        volatile float x=source>=0 && source<int(time)?values[source*channels+channel]:0.0f;
                        volatile float product=x*w;
                        sums[row]=sums[row]+product;
                    }
                }
            }
            for (uint32_t row=0;row<3;++row) result[row*16+out]=sums[row];
        }
        for (uint32_t row=0;row<3;++row)
            noc.async_write(CoreLocalMem<uint32_t>(optr+row*64),output,64,{},
                {.page_id=row,.offset_bytes=block*64});
        noc.async_write_barrier();
    }
}
