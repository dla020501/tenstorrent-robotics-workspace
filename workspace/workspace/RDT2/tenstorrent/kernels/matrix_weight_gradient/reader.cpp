#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t mt=get_compile_time_arg_val(0),nt=get_compile_time_arg_val(1),kt=get_compile_time_arg_val(2);
    constexpr uint32_t tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4),rows=get_compile_time_arg_val(5);
    constexpr uint32_t block=get_compile_time_arg_val(6);
    constexpr auto ad=TensorAccessorArgs<7>();
    constexpr auto ax=TensorAccessorArgs<decltype(ad)::next_compile_time_args_offset()>();
    TensorAccessor dy(ad,get_common_arg_val<uint32_t>(0),4096);
    TensorAccessor x(ax,get_common_arg_val<uint32_t>(1),4096);
    CircularBuffer first(0),second(1);Noc noc(0);
    for (uint32_t task=get_arg_val<uint32_t>(0);task<tasks;task+=cores) {
        for (uint32_t inner=0;inner<mt;++inner) {
            first.reserve_back(block);second.reserve_back(block);
            for (uint32_t tile=0;tile<block;++tile) {
                noc.async_read(dy,CoreLocalMem<uint32_t>(first.get_write_ptr()+tile*4096),4096,
                    {.page_id=inner*nt+(task/(kt/block))*block+tile},{});
                noc.async_read(x,CoreLocalMem<uint32_t>(second.get_write_ptr()+tile*4096),4096,
                    {.page_id=inner*kt+(task%(kt/block))*block+tile},{});
            }
            noc.async_read_barrier();
            if (inner+1==mt && rows%32) {
                auto a=reinterpret_cast<volatile uint32_t*>(first.get_write_ptr());
                auto b=reinterpret_cast<volatile uint32_t*>(second.get_write_ptr());
                for (uint32_t tile=0;tile<block;++tile) for (uint32_t r=rows%32;r<32;++r) for (uint32_t c=0;c<32;++c) {
                    const uint32_t index=tile*1024+(r/16)*512+(c/16)*256+(r%16)*16+c%16;
                    a[index]=0;b[index]=0;
                }
            }
            first.push_back(block);second.push_back(block);
        }
    }
}
