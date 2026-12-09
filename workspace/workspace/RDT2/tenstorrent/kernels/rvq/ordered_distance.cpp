#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "scalar_fp32.hpp"

void kernel_main() {
    constexpr auto aq=TensorAccessorArgs<0>();
    constexpr auto aw=TensorAccessorArgs<decltype(aq)::next_compile_time_args_offset()>();
    constexpr auto ad=TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    constexpr auto anq=TensorAccessorArgs<decltype(ad)::next_compile_time_args_offset()>();
    constexpr auto anw=TensorAccessorArgs<decltype(anq)::next_compile_time_args_offset()>();
    constexpr auto ap=TensorAccessorArgs<decltype(anw)::next_compile_time_args_offset()>();
    TensorAccessor queries(aq,get_common_arg_val<uint32_t>(0),128);
    TensorAccessor books(aw,get_common_arg_val<uint32_t>(1),128);
    TensorAccessor distances(ad,get_common_arg_val<uint32_t>(2),4096);
    TensorAccessor normalized_queries(anq,get_common_arg_val<uint32_t>(3),128);
    TensorAccessor normalized_books(anw,get_common_arg_val<uint32_t>(4),128);
    TensorAccessor products(ap,get_common_arg_val<uint32_t>(5),4096);
    const uint32_t first=get_arg_val<uint32_t>(0)*32;
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t qptr=scratch.get_write_ptr(),wptr=qptr+512,dptr=wptr+4096,pptr=dptr+512;
    Noc noc(0);
    for (uint32_t row=0;row<3;++row)
        noc.async_read(queries,CoreLocalMem<uint32_t>(qptr+row*128),128,{.page_id=row},{});
    for (uint32_t code=0;code<32;++code)
        noc.async_read(books,CoreLocalMem<uint32_t>(wptr+code*128),128,{.page_id=first+code},{});
    noc.async_read_barrier();
    auto q=reinterpret_cast<volatile float*>(qptr);
    auto w=reinterpret_cast<volatile float*>(wptr);
    auto distance=reinterpret_cast<volatile float*>(dptr);
    auto product=reinterpret_cast<volatile float*>(pptr);
    for (uint32_t row=0;row<3;++row) rvq_normalize_32(q+row*32);
    for (uint32_t code=0;code<32;++code) rvq_normalize_32(w+code*32);
    for (uint32_t row=0;row<3;++row) {
        const float q2=rvq_sum_squared_32(q+row*32);
        for (uint32_t code=0;code<32;++code) {
            const float w2=rvq_sum_squared_32(w+code*32);
            product[code]=rvq_dot_32(q+row*32,w+code*32);
            volatile float doubled=2.0f*product[code];
            volatile float initial=q2-doubled;
            distance[code]=initial+w2;
        }
        noc.async_write(CoreLocalMem<uint32_t>(dptr),distances,128,{},
            {.page_id=row,.offset_bytes=first*4});
        noc.async_write(CoreLocalMem<uint32_t>(pptr),products,128,{},
            {.page_id=row,.offset_bytes=first*4});
        if (first==0) noc.async_write(CoreLocalMem<uint32_t>(qptr+row*128),normalized_queries,128,{},
            {.page_id=row});
        noc.async_write_barrier();
    }
    for (uint32_t code=0;code<32;++code)
        noc.async_write(CoreLocalMem<uint32_t>(wptr+code*128),normalized_books,128,{},
            {.page_id=first+code});
    noc.async_write_barrier();
}
