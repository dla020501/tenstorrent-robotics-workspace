#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t kt=get_compile_time_arg_val(2),block=get_compile_time_arg_val(6);
    constexpr auto ad=TensorAccessorArgs<7>();
    constexpr auto ax=TensorAccessorArgs<decltype(ad)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    TensorAccessor target(ao,get_common_arg_val<uint32_t>(2),4096);
    CircularBuffer output(9);Noc noc(1);
    for (uint32_t task=get_arg_val<uint32_t>(0);task<tasks;task+=cores) {
        for (uint32_t n=0;n<block;++n) for (uint32_t k=0;k<block;++k) {
            output.wait_front(1);
            const uint32_t page=((task/(kt/block))*block+n)*kt+(task%(kt/block))*block+k;
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,4096,{}, {.page_id=page});
            noc.async_write_barrier();output.pop_front(1);
        }
    }
}
