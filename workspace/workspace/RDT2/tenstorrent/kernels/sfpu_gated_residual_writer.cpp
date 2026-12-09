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
    constexpr auto ax=TensorAccessorArgs<3>();
    constexpr auto ah=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ag=TensorAccessorArgs<decltype(ah)::next_compile_time_args_offset()>();
    constexpr auto ay=TensorAccessorArgs<decltype(ag)::next_compile_time_args_offset()>();
    constexpr auto ad=TensorAccessorArgs<decltype(ay)::next_compile_time_args_offset()>();
    TensorAccessor y(ay,get_common_arg_val<uint32_t>(3),2048);
    TensorAccessor g(ad,get_common_arg_val<uint32_t>(4),2048);
    CircularBuffer out(3),dg(5);
    Noc noc(1);
    for (uint32_t col=get_arg_val<uint32_t>(0);col<tiles;col+=cores) {
        out.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(out.get_read_ptr()),y,2048,{}, {.page_id=col});
        noc.async_write_barrier();out.pop_front(1);
        if constexpr (backward) {
            dg.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(dg.get_read_ptr()),g,2048,{}, {.page_id=col});
            noc.async_write_barrier();dg.pop_front(1);
        }
    }
}
