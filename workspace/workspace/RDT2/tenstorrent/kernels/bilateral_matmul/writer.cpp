#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t nt=get_compile_time_arg_val(1),tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t bm=get_compile_time_arg_val(5),bn=get_compile_time_arg_val(6);
    constexpr auto aa=TensorAccessorArgs<11>();
    constexpr auto ab=TensorAccessorArgs<decltype(aa)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    TensorAccessor target(ao,get_common_arg_val<uint32_t>(2),4096);
    CircularBuffer output(9);Noc noc(1);
    for (uint32_t task=get_arg_val<uint32_t>(0);task<tasks;task+=cores) {
        const uint32_t row=(task/(nt/bn))*bm,col=(task%(nt/bn))*bn;
        for (uint32_t i=0;i<bm;++i) for (uint32_t j=0;j<bn;++j) {
            output.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,4096,{}, {.page_id=(row+i)*nt+col+j});
            noc.async_write_barrier();output.pop_front(1);
        }
    }
}
