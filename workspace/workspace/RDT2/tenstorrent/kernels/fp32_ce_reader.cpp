#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

void kernel_main() {
    constexpr uint32_t groups=get_compile_time_arg_val(0),tiles=get_compile_time_arg_val(1);
    constexpr uint32_t vocab=get_compile_time_arg_val(2),rows=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr bool backward=get_compile_time_arg_val(5);
    constexpr auto ax=TensorAccessorArgs<7>();
    constexpr auto at=TensorAccessorArgs<decltype(ax)::next_compile_time_args_offset()>();
    TensorAccessor input(ax,get_common_arg_val<uint32_t>(0),4096);
    TensorAccessor target(at,get_common_arg_val<uint32_t>(1),rows*4);
    CircularBuffer values(0),indices(1),target_logits(5),scratch(6);Noc noc(0);
    for (uint32_t group=get_arg_val<uint32_t>(0);group<groups;group+=cores) {
        indices.reserve_back(1);
        read_target_indices_page_clamped(target,indices.get_write_ptr(),group,groups,rows*4,128);
        indices.push_back(1);
        if constexpr (!backward) {
            target_logits.reserve_back(1);
            auto output=reinterpret_cast<volatile uint32_t*>(target_logits.get_write_ptr());
            auto ids=reinterpret_cast<volatile uint32_t*>(indices.get_read_ptr());
            for (uint32_t i=0;i<1024;++i) output[i]=0;
            scratch.reserve_back(1);
            for (uint32_t row=0;row<32 && group*32+row<rows;++row) {
                const uint32_t id=ids[row];
                // Invalid targets are rejected by the host metadata producer.
                if (id<vocab) {
                    noc.async_read(input,CoreLocalMem<uint32_t>(scratch.get_write_ptr()),4096,
                        {.page_id=group*tiles+id/32},{});
                    noc.async_read_barrier();
                    auto data=reinterpret_cast<volatile uint32_t*>(scratch.get_write_ptr());
                    output[get_tilized_idx(row,0)]=data[get_tilized_idx(row,id)];
                }
            }
            scratch.push_back(1);scratch.wait_front(1);scratch.pop_front(1);
            target_logits.push_back(1);indices.pop_front(1);
        }
        for (uint32_t pass=0;pass<(backward?3U:2U);++pass) {
            for (uint32_t col=0;col<tiles;++col) {
                values.reserve_back(1);
                noc.async_read(input,CoreLocalMem<uint32_t>(values.get_write_ptr()),4096,{.page_id=group*tiles+col},{});
                noc.async_read_barrier();
                if (col+1==tiles && vocab%32) {
                    auto data=reinterpret_cast<volatile uint32_t*>(values.get_write_ptr());
                    for (uint32_t r=0;r<32;++r) for (uint32_t c=vocab%32;c<32;++c)
                        data[get_tilized_idx(r,c)]=0xFF800000U; // exp(-inf)=0, also safe in the max pass.
                }
                values.push_back(1);
            }
        }
    }
}
