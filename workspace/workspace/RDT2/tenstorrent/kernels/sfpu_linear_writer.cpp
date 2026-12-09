#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t nt = get_compile_time_arg_val(3);
    constexpr uint32_t slices = get_compile_time_arg_val(4);
    constexpr uint32_t tasks = get_compile_time_arg_val(5);
    constexpr uint32_t cores = get_compile_time_arg_val(6);
    constexpr uint32_t page_size = get_compile_time_arg_val(9);
    constexpr uint32_t row_bytes = page_size / 64;
    constexpr auto ax = TensorAccessorArgs<10>();
    constexpr auto aw = TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ab = TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    constexpr auto ao = TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    TensorAccessor target(ao, get_common_arg_val<uint32_t>(3), page_size);
    CircularBuffer output(3), zero(5);
    Noc noc(1);
    zero.reserve_back(1);
    const uint32_t zero_ptr = zero.get_write_ptr();
    volatile uint32_t* zero_data = reinterpret_cast<volatile uint32_t*>(zero_ptr);
    for (uint32_t i = 0; i < page_size/4; ++i) zero_data[i] = 0;
    for (uint32_t task = get_arg_val<uint32_t>(0); task < tasks; task += cores) {
        const uint32_t column = (task / slices) % nt;
        const uint32_t batch = task / (slices * nt);
        const uint32_t slice = task % slices;
        const uint32_t first_m = slice * 8;
        const uint32_t rows = m - first_m < 8 ? m - first_m : 8;
        const uint32_t write_rows = slice + 1 == slices ? 32 - first_m % 32 : rows;
        const uint32_t tile = (batch*((m+31)/32) + first_m/32) * nt + column;
        for (uint32_t r = 0; r < write_rows; ++r) {
            uint32_t src = zero_ptr;
            if (r < rows) {
                output.wait_front(1);
                src = output.get_read_ptr();
            }
            const uint32_t row = (first_m + r) % 32;
            const uint32_t offset = (row / 16) * (page_size/2) + (row % 16) * row_bytes;
            noc.async_write(CoreLocalMem<uint32_t>(src), target, row_bytes, {}, {.page_id=tile, .offset_bytes=offset});
            noc.async_write(CoreLocalMem<uint32_t>(src+page_size/4), target, row_bytes, {}, {.page_id=tile, .offset_bytes=offset+page_size/4});
            noc.async_write_barrier();
            if (r < rows) output.pop_front(1);
        }
    }
}
