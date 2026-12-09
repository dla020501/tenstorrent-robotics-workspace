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
    TensorAccessor gate(ag,get_common_arg_val<uint32_t>(0),2048);
    TensorAccessor up(au,get_common_arg_val<uint32_t>(1),2048);
    TensorAccessor dy(ad,get_common_arg_val<uint32_t>(2),2048);
    CircularBuffer gb(0),ub(1),db(2);
    Noc noc(0);
    for (uint32_t tile=get_arg_val<uint32_t>(0);tile<tiles;tile+=cores) {
        gb.reserve_back(1);ub.reserve_back(1);
        noc.async_read(gate,CoreLocalMem<uint32_t>(gb.get_write_ptr()),2048,{.page_id=tile},{});
        noc.async_read(up,CoreLocalMem<uint32_t>(ub.get_write_ptr()),2048,{.page_id=tile},{});
        if constexpr (backward) {
            db.reserve_back(1);
            noc.async_read(dy,CoreLocalMem<uint32_t>(db.get_write_ptr()),2048,{.page_id=tile},{});
        }
        noc.async_read_barrier();
        gb.push_back(1);ub.push_back(1);
        if constexpr (backward) db.push_back(1);
    }
}
