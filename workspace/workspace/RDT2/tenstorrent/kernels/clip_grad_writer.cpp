#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t phase=get_compile_time_arg_val(2);
    constexpr bool partition=get_compile_time_arg_val(3);
    constexpr auto accessor=TensorAccessorArgs<4>();
    CircularBuffer output(3),coefficient(5);
    Noc noc(1);
    if constexpr (phase==1) {
        TensorAccessor norm(accessor,get_common_arg_val<uint32_t>(1),4096);
        TensorAccessor coef(accessor,get_common_arg_val<uint32_t>(2),4096);
        output.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),norm,4096,{}, {.page_id=0});
        noc.async_write_barrier();output.pop_front(1);
        coefficient.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(coefficient.get_read_ptr()),coef,4096,{}, {.page_id=0});
        noc.async_write_barrier();coefficient.pop_front(1);
    } else {
        for (uint32_t p=0;p<get_arg_val<uint32_t>(0);++p) {
            const uint32_t offset=1+(partition?6:4)*p;
            if constexpr (phase==0) {
                TensorAccessor partial(accessor,get_common_arg_val<uint32_t>(0),4096);
                output.wait_front(1);
                noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),partial,4096,{},
                    {.page_id=get_arg_val<uint32_t>(offset+3)});
                noc.async_write_barrier();output.pop_front(1);
            } else {
                const uint32_t rows=get_arg_val<uint32_t>(offset+1),cols=get_arg_val<uint32_t>(offset+2);
                const uint32_t tiles=((rows+31)/32)*((cols+31)/32);
                TensorAccessor gradient(accessor,get_arg_val<uint32_t>(offset),4096);
                const uint32_t first=partition?get_arg_val<uint32_t>(offset+4):0;
                const uint32_t count=partition?get_arg_val<uint32_t>(offset+5):tiles;
                for (uint32_t tile=first;tile<first+count;++tile) {
                    output.wait_front(1);
                    noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),gradient,4096,{}, {.page_id=tile});
                    noc.async_write_barrier();output.pop_front(1);
                }
            }
        }
    }
}
