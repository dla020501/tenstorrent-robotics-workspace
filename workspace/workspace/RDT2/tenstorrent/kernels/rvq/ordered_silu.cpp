#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ordered_silu.hpp"

__attribute__((optimize("no-fast-math","fp-contract=off")))
void kernel_main() {
    constexpr uint32_t rows=get_compile_time_arg_val(0),width=get_compile_time_arg_val(1),size=rows*width;
    constexpr auto ai=TensorAccessorArgs<2>();
    constexpr auto ao=TensorAccessorArgs<decltype(ai)::next_compile_time_args_offset()>();
    TensorAccessor input(ai,get_common_arg_val<uint32_t>(0),width*4);
    TensorAccessor output(ao,get_common_arg_val<uint32_t>(1),width*4);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),optr=iptr+size*4;Noc noc(0);
    for (uint32_t row=0;row<rows;++row)
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr+row*width*4),width*4,{.page_id=row},{});
    noc.async_read_barrier();
    auto x=reinterpret_cast<volatile float*>(iptr),y=reinterpret_cast<volatile float*>(optr);
    for (uint32_t i=0;i<size;++i) y[i]=rvq_silu(x[i]);
    for (uint32_t row=0;row<rows;++row)
        noc.async_write(CoreLocalMem<uint32_t>(optr+row*width*4),output,width*4,{}, {.page_id=row});
    noc.async_write_barrier();
}
