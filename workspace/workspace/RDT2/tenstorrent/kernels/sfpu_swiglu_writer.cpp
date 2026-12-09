#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t tiles=get_compile_time_arg_val(0),cores=get_compile_time_arg_val(1);
    constexpr bool backward=get_compile_time_arg_val(2);
    constexpr auto ag=TensorAccessorArgs<3>();
    constexpr auto au=TensorAccessorArgs<decltype(ag)::next_compile_time_args_offset()>();
    constexpr auto ad=TensorAccessorArgs<decltype(au)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ad)::next_compile_time_args_offset()>();
    constexpr auto av=TensorAccessorArgs<decltype(ao)::next_compile_time_args_offset()>();
    TensorAccessor out(ao,get_common_arg_val<uint32_t>(3),2048);
    TensorAccessor grad_up(av,get_common_arg_val<uint32_t>(4),2048);
    CircularBuffer ob(5),vb(6);
    Noc noc(1);
    for (uint32_t tile=get_arg_val<uint32_t>(0);tile<tiles;tile+=cores) {
        ob.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(ob.get_read_ptr()),out,2048,{}, {.page_id=tile});
        noc.async_write_barrier();ob.pop_front(1);
        if constexpr (backward) {
            vb.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(vb.get_read_ptr()),grad_up,2048,{}, {.page_id=tile});
            noc.async_write_barrier();vb.pop_front(1);
        }
    }
}
