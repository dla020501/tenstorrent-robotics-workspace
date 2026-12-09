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
    constexpr auto ax=TensorAccessorArgs<3>();
    constexpr auto ah=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ag=TensorAccessorArgs<decltype(ah)::next_compile_time_args_offset()>();
    TensorAccessor x(ax,get_common_arg_val<uint32_t>(0),2048);
    TensorAccessor h(ah,get_common_arg_val<uint32_t>(1),2048);
    TensorAccessor g(ag,get_common_arg_val<uint32_t>(2),2048);
    CircularBuffer xb(0),hb(1),gb(2);
    Noc noc(0);
    for (uint32_t col=get_arg_val<uint32_t>(0);col<tiles;col+=cores) {
        xb.reserve_back(1);hb.reserve_back(1);gb.reserve_back(1);
        noc.async_read(x,CoreLocalMem<uint32_t>(xb.get_write_ptr()),2048,{.page_id=col},{});
        noc.async_read(h,CoreLocalMem<uint32_t>(hb.get_write_ptr()),2048,{.page_id=col},{});
        noc.async_read(g,CoreLocalMem<uint32_t>(gb.get_write_ptr()),2048,{.page_id=col},{});
        noc.async_read_barrier();
        xb.push_back(1);hb.push_back(1);gb.push_back(1);
    }
}
