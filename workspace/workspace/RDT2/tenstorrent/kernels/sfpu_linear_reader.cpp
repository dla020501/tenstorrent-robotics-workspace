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
    constexpr uint32_t kt = get_compile_time_arg_val(2);
    constexpr uint32_t nt_count = get_compile_time_arg_val(3);
    constexpr uint32_t slices = get_compile_time_arg_val(4);
    constexpr uint32_t tasks = get_compile_time_arg_val(5);
    constexpr uint32_t cores = get_compile_time_arg_val(6);
    constexpr uint32_t chunk = get_compile_time_arg_val(7);
    constexpr bool has_bias = get_compile_time_arg_val(8);
    constexpr uint32_t page_size = get_compile_time_arg_val(9);
    constexpr uint32_t row_bytes = page_size / 64;
    constexpr auto ax = TensorAccessorArgs<10>();
    constexpr auto aw = TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    constexpr auto ab = TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    TensorAccessor x(ax, get_common_arg_val<uint32_t>(0), page_size);
    TensorAccessor w(aw, get_common_arg_val<uint32_t>(1), page_size);
    TensorAccessor bias(ab, get_common_arg_val<uint32_t>(2), page_size);
    CircularBuffer a(0), b(1), bias_cb(2);
    Noc noc(0);
    for (uint32_t task = get_arg_val<uint32_t>(0); task < tasks; task += cores) {
        const uint32_t nt = (task / slices) % nt_count;
        const uint32_t batch = task / (slices * nt_count);
        const uint32_t first_m = (task % slices) * 8;
        const uint32_t rows = m - first_m < 8 ? m - first_m : 8;
        if constexpr (has_bias) {
            bias_cb.reserve_back(1);
            noc.async_read(bias, CoreLocalMem<uint32_t>(bias_cb.get_write_ptr()), page_size, {.page_id=nt}, {});
            noc.async_read_barrier();
            bias_cb.push_back(1);
        }
        for (uint32_t k0 = 0; k0 < kt; k0 += chunk) {
            b.reserve_back(chunk);
            for (uint32_t k = 0; k < chunk; ++k) {
                const uint32_t ptr = b.get_write_ptr() + k * page_size;
                if (k0 + k < kt) {
                    noc.async_read(w, CoreLocalMem<uint32_t>(ptr), page_size, {.page_id=(batch*nt_count+nt)*kt+k0+k}, {});
                } else {
                    volatile uint32_t* zero = reinterpret_cast<volatile uint32_t*>(ptr);
                    for (uint32_t i = 0; i < page_size/4; ++i) zero[i] = 0;
                }
            }
            noc.async_read_barrier();
            b.push_back(chunk);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t row = first_m + r;
                const uint32_t offset = ((row % 32) / 16) * (page_size/2) + (row % 16) * row_bytes;
                for (uint32_t k = 0; k < chunk; ++k) {
                    a.reserve_back(1);
                    const uint32_t ptr = a.get_write_ptr();
                    if (k0 + k < kt) {
                        const uint32_t tile = (batch*((m+31)/32) + row/32) * kt + k0 + k;
                        // Blackhole DRAM reads require matching 64-byte
                        // alignment. Read the row pair, then select its half.
                        const uint32_t aligned = offset & ~63u;
                        noc.async_read(x, CoreLocalMem<uint32_t>(ptr), 64, {.page_id=tile, .offset_bytes=aligned}, {});
                        noc.async_read(x, CoreLocalMem<uint32_t>(ptr+page_size/4), 64, {.page_id=tile, .offset_bytes=aligned+page_size/4}, {});
                        noc.async_read_barrier();
                        if constexpr (page_size == 2048) {
                          if (offset & 32u) {
                            volatile uint32_t* left = reinterpret_cast<volatile uint32_t*>(ptr);
                            volatile uint32_t* right = reinterpret_cast<volatile uint32_t*>(ptr+512);
                            for (uint32_t i = 0; i < 8; ++i) {
                                left[i] = left[i+8];
                                right[i] = right[i+8];
                            }
                          }
                        }
                    } else {
                        volatile uint32_t* left = reinterpret_cast<volatile uint32_t*>(ptr);
                        volatile uint32_t* right = reinterpret_cast<volatile uint32_t*>(ptr+page_size/4);
                        for (uint32_t i = 0; i < row_bytes/4; ++i) left[i] = right[i] = 0;
                    }
                    a.push_back(1);
                }
            }
        }
    }
}
