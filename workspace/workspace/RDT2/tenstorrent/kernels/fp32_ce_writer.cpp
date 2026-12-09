#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

void kernel_main() {
    constexpr uint32_t groups=get_compile_time_arg_val(0),tiles=get_compile_time_arg_val(1),vocab=get_compile_time_arg_val(2);
    constexpr uint32_t rows=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr bool backward=get_compile_time_arg_val(5);
    constexpr uint32_t scale_bits=get_compile_time_arg_val(6);
    constexpr auto ax=TensorAccessorArgs<7>();
    constexpr auto at=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(at)::next_compile_time_args_offset()>();
    TensorAccessor target(ao,get_common_arg_val<uint32_t>(2),4096);
    CircularBuffer indices(1),output(4);Noc noc(1);
    for (uint32_t group=get_arg_val<uint32_t>(0);group<groups;group+=cores) {
        if constexpr (backward) indices.wait_front(1);
        for (uint32_t col=0;col<(backward?tiles:1U);++col) {
            output.wait_front(1);
            if constexpr (backward) {
                auto ids=reinterpret_cast<volatile uint32_t*>(indices.get_read_ptr());
                auto data=reinterpret_cast<volatile float*>(output.get_read_ptr());
                const float scale=uint32_to_float(scale_bits);
                for (uint32_t row=0;row<32 && group*32+row<rows;++row) {
                    const uint32_t id=ids[row];
                    if (id<vocab && id/32==col) data[get_tilized_idx(row,id)]-=scale;
                }
            }
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,4096,{},
                {.page_id=backward?group*tiles+col:group});
            noc.async_write_barrier();output.pop_front(1);
        }
        if constexpr (backward) indices.pop_front(1);
    }
}
