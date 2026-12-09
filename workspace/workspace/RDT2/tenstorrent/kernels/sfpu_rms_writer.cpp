#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr uint32_t tiles = get_compile_time_arg_val(1);
    constexpr uint32_t cores = get_compile_time_arg_val(2);
    constexpr bool backward = get_compile_time_arg_val(3);
    constexpr auto ax = TensorAccessorArgs<6>();
    constexpr auto ad = TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ar = TensorAccessorArgs<decltype(ad)::next_compile_time_args_offset()>();
    constexpr auto ay = TensorAccessorArgs<decltype(ar)::next_compile_time_args_offset()>();
    TensorAccessor inv(ar,get_common_arg_val<uint32_t>(2),4096);
    const uint32_t tile_bytes = get_tile_size(3);
    TensorAccessor y(ay,get_common_arg_val<uint32_t>(3),tile_bytes);
    CircularBuffer inverse(5),output(3);
    Noc noc(1);
    for (uint32_t row=get_arg_val<uint32_t>(0);row<groups;row+=cores) {
        if constexpr (!backward) {
            inverse.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(inverse.get_read_ptr()),inv,4096,{}, {.page_id=row});
            noc.async_write_barrier();
            inverse.pop_front(1);
        }
        for (uint32_t col=0;col<tiles;++col) {
            output.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),y,tile_bytes,{}, {.page_id=row*tiles+col});
            noc.async_write_barrier();
            output.pop_front(1);
        }
    }
}
