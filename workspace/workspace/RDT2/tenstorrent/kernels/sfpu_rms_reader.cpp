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
    const uint32_t tile_bytes = get_tile_size(0);
    TensorAccessor x(ax,get_common_arg_val<uint32_t>(0),tile_bytes);
    TensorAccessor dy(ad,get_common_arg_val<uint32_t>(1),tile_bytes);
    TensorAccessor inv(ar,get_common_arg_val<uint32_t>(2),4096);
    CircularBuffer input(0),gradient(1),inverse(2);
    Noc noc(0);
    for (uint32_t row=get_arg_val<uint32_t>(0);row<groups;row+=cores) {
        if constexpr (backward) {
            inverse.reserve_back(1);
            noc.async_read(inv,CoreLocalMem<uint32_t>(inverse.get_write_ptr()),4096,{.page_id=row},{});
            noc.async_read_barrier();
            inverse.push_back(1);
        }
        for (uint32_t pass=0;pass<2;++pass) {
            for (uint32_t col=0;col<tiles;++col) {
                input.reserve_back(1);
                if constexpr (backward) gradient.reserve_back(1);
                noc.async_read(x,CoreLocalMem<uint32_t>(input.get_write_ptr()),tile_bytes,{.page_id=row*tiles+col},{});
                if constexpr (backward) {
                    noc.async_read(dy,CoreLocalMem<uint32_t>(gradient.get_write_ptr()),tile_bytes,{.page_id=row*tiles+col},{});
                }
                noc.async_read_barrier();
                input.push_back(1);
                if constexpr (backward) gradient.push_back(1);
            }
        }
    }
}
